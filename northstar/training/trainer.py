"""The training loop: rollout collection, PPO updates, evaluation, checkpoints."""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from northstar.config import TrainConfig
from northstar.eval.evaluator import Evaluator, write_evaluation
from northstar.experiments.collectors import episode_breakdown
from northstar.experiments.recorder import ExperimentRecorder
from northstar.rl.ppo import PPO
from northstar.rl.rollout import RolloutBuffer
from northstar.rl.vec_env import make_vec_env
from northstar.training.checkpoint import (
    CheckpointManager,
    build_checkpoint,
    load_checkpoint,
)
from northstar.training.run import RunLayout
from northstar.utils.device import hardware_summary, resolve_device, set_torch_threads
from northstar.utils.logging_utils import JsonlWriter, get_logger, write_json
from northstar.utils.metrics import summarize_episodes
from northstar.utils.seeding import (
    derive_seed,
    restore_rng_state,
    rng_state,
    seed_everything,
)


class Trainer:
    """Owns one experiment: environments, learner, evaluation and artefacts."""

    def __init__(self, cfg: TrainConfig, layout: RunLayout) -> None:
        cfg.validate()
        self.cfg = cfg
        self.layout = layout
        self.logger = get_logger("train")

        self.vec = None
        self.agent: Optional[PPO] = None
        self.evaluator: Optional[Evaluator] = None
        self.checkpoints: Optional[CheckpointManager] = None
        self.metrics_writer: Optional[JsonlWriter] = None
        self.recorder: Optional[ExperimentRecorder] = None

        self.obs_dim = 0
        self.num_actions = 4
        self.device = "cpu"
        self.hardware: Dict[str, Any] = {}

        self.iteration = 0
        self.total_steps = 0
        self.start_iteration = 0
        self.episodes: Deque[Dict[str, Any]] = deque(maxlen=400)
        self.history: List[Dict[str, Any]] = []
        self._start_time = 0.0
        self._session_start_steps = 0
        self._last_eval: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def setup(self) -> None:
        cfg = self.cfg
        seed_everything(cfg.seed)
        set_torch_threads(cfg.torch_threads)
        self.hardware = hardware_summary()

        if cfg.resume:
            payload = load_checkpoint(cfg.resume)
            self.start_iteration = int(payload.get("iteration", 0))
            self.logger.info(
                "resuming from %s (iteration %d, %d steps)",
                cfg.resume,
                self.start_iteration,
                int(payload.get("total_steps", 0)),
            )

        # Environments first: the observation dimension sizes the network.
        self.vec = make_vec_env(cfg, base_seed=cfg.seed, seed_stream="train")
        self.obs_dim = self.vec.observation_dim
        self.num_actions = self.vec.num_actions

        self.device = resolve_device(
            cfg.device,
            obs_dim=self.obs_dim,
            hidden=cfg.ppo.hidden_sizes,
            num_actions=self.num_actions,
            benchmark=cfg.benchmark_device,
            logger=self.logger,
        )
        self.agent = PPO(cfg.ppo, self.obs_dim, self.num_actions, device=self.device)
        self.checkpoints = CheckpointManager(self.layout.checkpoints_dir, keep=cfg.keep_checkpoints)
        self.evaluator = Evaluator(
            cfg.env,
            seed=derive_seed(cfg.seed, "eval"),
            deterministic=cfg.eval.deterministic,
            difficulties=cfg.eval.difficulties,
        )
        self.metrics_writer = JsonlWriter(self.layout.metrics_path)

        if cfg.resume:
            self._apply_resume(load_checkpoint(cfg.resume))

        self.layout.record_meta(
            cfg,
            extra={
                "hardware": self.hardware,
                "device": self.device,
                "obs_dim": self.obs_dim,
                "num_actions": self.num_actions,
                "num_parameters": self.agent.model.num_parameters,
                "observation_layout": self.vec.envs[0].observation_layout
                if hasattr(self.vec, "envs")
                else [],
                "resumed_from": cfg.resume,
            },
        )
        if cfg.record_experiments:
            self.recorder = ExperimentRecorder(
                cfg,
                experiment_root=cfg.experiments_dir or None,
                experiment_id=cfg.experiment_id or None,
                description=cfg.experiment_description,
                logger=self.logger,
            )
            self.recorder.start(
                obs_dim=self.obs_dim,
                num_actions=self.num_actions,
                num_parameters=self.agent.model.num_parameters,
                device=self.device,
                hardware=self.hardware,
                model_state=self.agent.model.state_dict(),
                observation_layout=self.vec.envs[0].observation_layout
                if hasattr(self.vec, "envs")
                else None,
                resumed_from=cfg.resume,
                eval_seed=derive_seed(cfg.seed, "eval"),
            )

        self.logger.info(
            "run directory: %s | device=%s | obs_dim=%d | parameters=%d | envs=%d (%s)",
            self.layout.run_dir,
            self.device,
            self.obs_dim,
            self.agent.model.num_parameters,
            cfg.num_envs,
            cfg.vec_backend,
        )

    def _apply_resume(self, payload: Dict[str, Any]) -> None:
        if int(payload["obs_dim"]) != self.obs_dim:
            raise RuntimeError(
                f"checkpoint observation size {payload['obs_dim']} does not match the "
                f"environment ({self.obs_dim}); the observation config changed"
            )
        self.agent.load_state_dict(payload, load_optimizer=True)
        self.iteration = int(payload.get("iteration", 0))
        self.start_iteration = self.iteration
        self.total_steps = int(payload.get("total_steps", 0))
        best = payload.get("best") or {}
        if best:
            self.checkpoints.best = dict(best)
        self.history = list(payload.get("history", [])) or self.checkpoints.history()
        restore_rng_state(payload.get("rng", {}))
        self.logger.info(
            "restored policy (iteration %d, steps %d, best success %.3f)",
            self.iteration,
            self.total_steps,
            float(self.checkpoints.best.get("success_rate", -1.0)),
        )

    # ------------------------------------------------------------------
    # Rollout collection
    # ------------------------------------------------------------------
    def collect_rollout(self, obs: np.ndarray) -> Tuple[RolloutBuffer, np.ndarray, Dict[str, float]]:
        """Gather one rollout of ``rollout_length`` steps from all environments."""
        cfg = self.cfg
        length, num_envs = cfg.rollout_length, cfg.num_envs
        buffer = RolloutBuffer(length, num_envs, self.obs_dim)
        truncated_obs = np.zeros((length, num_envs, self.obs_dim), dtype=np.float32)
        truncated_mask = np.zeros((length, num_envs), dtype=bool)
        entropy_sum = 0.0

        for step in range(length):
            output = self.agent.act(obs)
            actions = output["actions"]
            entropy_sum += float(output["entropy"])
            next_obs, rewards, terminated, truncated, infos = self.vec.step(actions)
            buffer.add(
                obs,
                actions,
                output["log_probs"],
                output["values"],
                rewards,
                terminated,
                truncated,
            )
            for index, info in enumerate(infos):
                if truncated[index] and "terminal_observation" in info:
                    truncated_obs[step, index] = info["terminal_observation"]
                    truncated_mask[step, index] = True
                episode = info.get("episode")
                if episode:
                    self.episodes.append(episode)
            obs = next_obs

        last_values = self.agent.value(obs)
        truncated_values = np.zeros((length, num_envs), dtype=np.float32)
        if truncated_mask.any():
            rows = truncated_obs[truncated_mask]
            truncated_values[truncated_mask] = self.agent.value(rows)
        buffer.compute_gae(cfg.ppo.gamma, cfg.ppo.gae_lambda, last_values, truncated_values)
        stats = buffer.statistics()
        stats["entropy_before_update"] = entropy_sum / max(1, length)
        return buffer, obs, stats

    # ------------------------------------------------------------------
    # Evaluation & checkpoints
    # ------------------------------------------------------------------
    def _payload(self, metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return build_checkpoint(
            agent=self.agent,
            cfg=self.cfg,
            iteration=self.iteration,
            total_steps=self.total_steps,
            best=self.checkpoints.best_eval(),
            history=self.history,
            rng=rng_state(),
            metrics=metrics or {},
            hardware=self.hardware,
        )

    def evaluate(self, difficulties: Optional[List[str]] = None, episodes: Optional[int] = None) -> Dict[str, Any]:
        assert self.evaluator is not None
        result = self.evaluator.evaluate(
            self.agent,
            episodes=episodes or self.cfg.eval.episodes,
            difficulties=difficulties or self.cfg.eval.difficulties,
            include_episodes=False,
        )
        return result

    def _handle_evaluation(self, result: Dict[str, Any], tag: str = "eval") -> None:
        aggregate = result["aggregate"]
        success = float(aggregate.get("success_rate", float("nan")))
        mean_time = float(aggregate.get("mean_time", float("inf")))
        if success == success:  # not NaN
            record = {
                "type": "eval",
                "tag": tag,
                "iteration": self.iteration,
                "total_steps": self.total_steps,
                "success_rate": success,
                "collision_rate": aggregate.get("collision_rate"),
                "timeout_rate": aggregate.get("timeout_rate"),
                "mean_reward": aggregate.get("mean_reward"),
                "completion_time": aggregate.get("mean_time"),
                "path_length": aggregate.get("mean_path_length"),
                "efficiency": aggregate.get("mean_efficiency"),
                "by_difficulty": {
                    name: {
                        "success_rate": stats.get("success_rate"),
                        "collision_rate": stats.get("collision_rate"),
                        "mean_time": stats.get("mean_time"),
                        "mean_efficiency": stats.get("mean_efficiency"),
                    }
                    for name, stats in result.get("by_difficulty", {}).items()
                },
            }
            self.metrics_writer.write(record)
            promoted = self.checkpoints.save_best(self._payload(record), aggregate)
            if self.recorder is not None:
                self.recorder.log_evaluation(
                    result, tag=tag, iteration=self.iteration, total_steps=self.total_steps
                )
                if promoted:
                    self.recorder.log_checkpoint(
                        self.checkpoints.best_path,
                        kind="best",
                        iteration=self.iteration,
                        score=success,
                        promoted=True,
                    )
            self.logger.info(
                "eval @ it %d: success=%.3f collision=%.3f time=%.1fs efficiency=%.2f%s",
                self.iteration,
                success,
                float(aggregate.get("collision_rate", float("nan"))),
                mean_time,
                float(aggregate.get("mean_efficiency", float("nan"))),
                f" -> new best v{self.checkpoints.best.get('version')}" if promoted else "",
            )
            if promoted:
                self.history = self.checkpoints.history()
            self._last_eval = record

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def train(self) -> Dict[str, Any]:
        if self.agent is None:
            self.setup()
        cfg = self.cfg
        self._start_time = time.time()
        self._session_start_steps = self.total_steps
        obs, _infos = self.vec.reset()
        interrupted = False
        last_metrics: Dict[str, Any] = {}

        try:
            while self.iteration < cfg.iterations:
                iteration_start = time.time()
                buffer, obs, rollout_stats = self.collect_rollout(obs)
                self.total_steps += buffer.filled * cfg.num_envs

                progress = self.iteration / max(1, cfg.iterations - 1)
                if cfg.ppo.lr_schedule == "linear":
                    lr_scale = max(0.05, 1.0 - 0.95 * progress)
                else:
                    lr_scale = 1.0
                update_stats = self.agent.update(buffer, lr_scale=lr_scale)
                self.iteration += 1

                episode_list = list(self.episodes)
                episode_stats = summarize_episodes(episode_list)
                breakdown = episode_breakdown(episode_list)
                elapsed = max(1e-9, time.time() - self._start_time)
                session_steps = self.total_steps - self._session_start_steps
                metrics = {
                    "type": "iteration",
                    "iteration": self.iteration,
                    "total_steps": self.total_steps,
                    "time_elapsed": round(elapsed, 2),
                    "steps_per_second": round(session_steps / elapsed, 1),
                    "iteration_seconds": round(time.time() - iteration_start, 3),
                    "num_envs": cfg.num_envs,
                    "vec_backend": cfg.vec_backend,
                    "device": self.device,
                    "episodes": episode_stats["episodes"],
                    "episode_reward": _clean(episode_stats["mean_reward"]),
                    "success_rate": _clean(episode_stats["success_rate"]),
                    "collision_rate": _clean(episode_stats["collision_rate"]),
                    "timeout_rate": _clean(episode_stats["timeout_rate"]),
                    "completion_time": _clean(episode_stats["mean_time"]),
                    "path_length": _clean(episode_stats["mean_path_length"]),
                    "final_distance": _clean(episode_stats["mean_final_distance"]),
                    "efficiency": _clean(episode_stats["mean_efficiency"]),
                    "policy_loss": _clean(update_stats.get("policy_loss")),
                    "value_loss": _clean(update_stats.get("value_loss")),
                    "entropy": _clean(update_stats.get("entropy")),
                    "approx_kl": _clean(update_stats.get("approx_kl")),
                    "clip_fraction": _clean(update_stats.get("clip_fraction")),
                    "learning_rate": _clean(update_stats.get("learning_rate")),
                    "explained_variance": _clean(rollout_stats.get("explained_variance")),
                    "reward_sum": _clean(rollout_stats.get("reward_sum")),
                    "episode_reward_std": _clean(breakdown["reward_distribution"].get("std")),
                    "episode_reward_median": _clean(breakdown["reward_distribution"].get("median")),
                    "episode_length_mean": _clean(
                        breakdown["length_steps_distribution"].get("mean")
                    ),
                    "grad_norm": _clean(update_stats.get("grad_norm")),
                    "epochs_run": _clean(update_stats.get("epochs_run")),
                    "by_difficulty": {
                        name: {
                            "episodes": stats.get("episodes"),
                            "success_rate": stats.get("success_rate"),
                            "collision_rate": stats.get("collision_rate"),
                            "timeout_rate": stats.get("timeout_rate"),
                        }
                        for name, stats in breakdown.get("by_difficulty", {}).items()
                    },
                    "by_worker": {
                        name: {
                            "episodes": stats.get("episodes"),
                            "success_rate": stats.get("success_rate"),
                        }
                        for name, stats in breakdown.get("by_worker", {}).items()
                    },
                    "best_success_rate": _clean(self.checkpoints.best.get("success_rate")),
                    "best_iteration": self.checkpoints.best.get("iteration"),
                    "best_version": self.checkpoints.best.get("version"),
                }
                last_metrics = metrics
                self.metrics_writer.write(metrics)
                if self.recorder is not None:
                    self.recorder.log_iteration(metrics, breakdown, wall_clock_s=elapsed)
                self._log_iteration(metrics)

                if cfg.eval.enabled and (
                    self.iteration % cfg.eval.interval == 0
                    or self.iteration == cfg.iterations
                ):
                    result = self.evaluate()
                    write_evaluation(result, self.layout.eval_dir / f"iter_{self.iteration:06d}.json")
                    self._handle_evaluation(result)

                if self.iteration % cfg.checkpoint_interval == 0:
                    payload = self._payload(metrics)
                    last_path = self.checkpoints.save_last(payload)
                    snapshot_path = self.checkpoints.save_snapshot(payload, self.iteration)
                    if self.recorder is not None:
                        self.recorder.log_checkpoint(
                            last_path, kind="last", iteration=self.iteration
                        )
                        self.recorder.log_checkpoint(
                            snapshot_path, kind="snapshot", iteration=self.iteration
                        )

                if cfg.max_steps and self.total_steps >= cfg.max_steps:
                    self.logger.info("step cap reached (%d steps)", self.total_steps)
                    break
        except KeyboardInterrupt:
            interrupted = True
            self.logger.warning("training interrupted; saving checkpoint")
        except Exception as exc:
            if self.recorder is not None:
                self.recorder.finish(
                    {
                        "iterations": self.iteration,
                        "total_steps": self.total_steps,
                        "session_steps": self.total_steps - self._session_start_steps,
                        "device": self.device,
                        "num_envs": cfg.num_envs,
                        "vec_backend": cfg.vec_backend,
                        "obs_dim": self.obs_dim,
                        "num_parameters": self.agent.model.num_parameters
                        if self.agent is not None
                        else None,
                        "hardware": self.hardware,
                        "config": cfg.to_dict(),
                    },
                    error=f"{type(exc).__name__}: {exc}",
                    model_state=self.agent.model.state_dict() if self.agent is not None else None,
                )
            self.close()
            raise

        elapsed = max(1e-9, time.time() - self._start_time)
        session_steps = self.total_steps - self._session_start_steps
        payload = self._payload(last_metrics)
        final_last = self.checkpoints.save_last(payload)
        if self.recorder is not None:
            self.recorder.log_checkpoint(final_last, kind="last", iteration=self.iteration)

        final_eval = None
        if cfg.eval.final_eval and not interrupted:
            self.logger.info(
                "final evaluation on %s (%d episodes each)",
                ", ".join(cfg.eval.final_difficulties),
                cfg.eval.final_episodes,
            )
            final_eval = self.evaluate(
                difficulties=cfg.eval.final_difficulties, episodes=cfg.eval.final_episodes
            )
            write_evaluation(final_eval, self.layout.run_dir / "final_eval.json")
            self.checkpoints.save_evaluation(final_eval, self.iteration)
            write_evaluation(
                final_eval,
                self.layout.run_dir / "final_eval.json",
                self.layout.run_dir / "final_eval.csv",
            )
            self._handle_evaluation(final_eval, tag="final")

        summary = {
            "run_dir": str(self.layout.run_dir),
            "iterations": self.iteration,
            "total_steps": self.total_steps,
            "session_steps": session_steps,
            "elapsed_seconds": round(elapsed, 2),
            "steps_per_second": round(session_steps / elapsed, 1),
            "device": self.device,
            "num_envs": cfg.num_envs,
            "vec_backend": cfg.vec_backend,
            "obs_dim": self.obs_dim,
            "num_parameters": self.agent.model.num_parameters,
            "interrupted": interrupted,
            "best": self.checkpoints.best,
            "best_history": self.checkpoints.history(),
            "final_metrics": last_metrics,
            "final_eval": final_eval["aggregate"] if final_eval else None,
            "hardware": self.hardware,
            "config": cfg.to_dict(),
        }
        if self.recorder is not None:
            report = self.recorder.finish(
                summary,
                interrupted=interrupted,
                model_state=self.agent.model.state_dict(),
            )
            summary["experiment_report"] = str(report) if report else None
            summary["experiment_dir"] = (
                str(self.recorder.experiment.experiment_dir) if self.recorder.experiment else None
            )
            summary["session_id"] = self.recorder.session.session_id if self.recorder.session else None
        write_json(self.layout.summary_path, summary)
        if summary.get("experiment_report"):
            self.logger.info("experiment report: %s", summary["experiment_report"])
        self.logger.info(
            "training finished: %d iterations, %d steps total (%d this session), "
            "%.1f steps/s, best success %.3f",
            self.iteration,
            self.total_steps,
            session_steps,
            session_steps / elapsed,
            float(self.checkpoints.best.get("success_rate", float("nan"))),
        )
        self.close()
        return summary

    # ------------------------------------------------------------------
    def _log_iteration(self, metrics: Dict[str, Any]) -> None:
        best_success = metrics.get("best_success_rate")
        best_text = (
            f"{best_success:.2f}@{metrics.get('best_iteration')}"
            if isinstance(best_success, float)
            else "n/a"
        )
        self.logger.info(
            "it %4d/%4d | steps %8d | %6.0f sps | eps %3d | R %7.2f | succ %5.2f | "
            "coll %5.2f | time %5.1fs | path %5.1f | pi %7.4f | v %8.2f | H %5.3f | best %s",
            metrics["iteration"],
            self.cfg.iterations,
            metrics["total_steps"],
            metrics["steps_per_second"],
            metrics["episodes"],
            _num(metrics["episode_reward"]),
            _num(metrics["success_rate"]),
            _num(metrics["collision_rate"]),
            _num(metrics["completion_time"]),
            _num(metrics["path_length"]),
            _num(metrics["policy_loss"]),
            _num(metrics["value_loss"]),
            _num(metrics["entropy"]),
            best_text,
        )

    def close(self) -> None:
        if self.metrics_writer is not None:
            self.metrics_writer.close()
        if self.vec is not None:
            self.vec.close()


def _clean(value: Any) -> Any:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    if number != number or math.isinf(number):
        return None
    return round(number, 5)


def _num(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number

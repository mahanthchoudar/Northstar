"""Checkpoint format, atomic saving and best-model versioning.

Checkpoint layout (a single ``torch.save`` payload)::

    format          "northstar-checkpoint"
    version         1
    iteration       completed PPO iterations
    total_steps     environment steps consumed
    obs_dim         network input size (must match the environment)
    num_actions     action space size
    hidden_sizes    policy layer sizes
    model           ActorCritic state dict (CPU tensors)
    optimizer       Adam state dict (CPU tensors)
    best            {"success_rate", "mean_time", "iteration", "version"}
    history         list of best-model records
    config          full training config (dict) for reproducible reloads
    env_config      environment config (dict) used for evaluation
    rng             python/numpy/torch RNG snapshots
    hardware        machine information

``best.pt`` is only replaced when the evaluation score strictly improves, and
every improvement is also archived under ``checkpoints/versions/`` so the
training history is never lost.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from northstar.config import TrainConfig, config_from_checkpoint_dict
from northstar.rl.ppo import PPO
from northstar.utils.logging_utils import read_json, write_json

CHECKPOINT_FORMAT = "northstar-checkpoint"
CHECKPOINT_VERSION = 1


class CheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be read or is incompatible."""


def _cpu_state(state: Dict[str, Any]) -> Dict[str, Any]:
    def convert(value: Any) -> Any:
        if torch.is_tensor(value):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, tuple):
            return tuple(convert(item) for item in value)
        return value

    return convert(state)


def build_checkpoint(
    *,
    agent: PPO,
    cfg: TrainConfig,
    iteration: int,
    total_steps: int,
    best: Dict[str, Any],
    history: List[Dict[str, Any]],
    rng: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    hardware: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "iteration": int(iteration),
        "total_steps": int(total_steps),
        "obs_dim": int(agent.model.obs_dim),
        "num_actions": int(agent.model.num_actions),
        "hidden_sizes": list(agent.model.hidden_sizes),
        "activation": agent.model.activation,
        "model": _cpu_state(agent.model.state_dict()),
        "optimizer": _cpu_state(agent.optimizer.state_dict()),
        "ppo_config": {
            "learning_rate": agent.cfg.learning_rate,
            "gamma": agent.cfg.gamma,
            "gae_lambda": agent.cfg.gae_lambda,
            "clip_ratio": agent.cfg.clip_ratio,
        },
        "best": dict(best),
        "history": list(history),
        "config": cfg.to_dict(),
        "env_config": cfg.env.to_dict(),
        "rng": rng or {},
        "metrics": metrics or {},
        "hardware": hardware or {},
    }


def save_checkpoint(payload: Dict[str, Any], path: "str | os.PathLike[str]") -> Path:
    """Atomically write a checkpoint (temp file + ``os.replace``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path: "str | os.PathLike[str]") -> Dict[str, Any]:
    """Read and validate a checkpoint payload."""
    path = Path(path)
    if not path.exists():
        raise CheckpointError(f"checkpoint not found: {path}")
    try:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  # older torch without weights_only
            payload = torch.load(path, map_location="cpu")
    except Exception as exc:
        raise CheckpointError(f"failed to read checkpoint {path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(f"{path} is not a Northstar checkpoint")
    return payload


def policy_from_checkpoint(
    path: "str | os.PathLike[str]",
    device: str = "cpu",
    load_optimizer: bool = False,
) -> Tuple[PPO, Dict[str, Any], TrainConfig]:
    """Rebuild a :class:`PPO` policy (and its config) from a checkpoint."""
    payload = load_checkpoint(path)
    cfg = config_from_checkpoint_dict(payload["config"])
    agent = PPO(cfg.ppo, int(payload["obs_dim"]), int(payload["num_actions"]), device=device)
    agent.load_state_dict(
        {"model": payload["model"], "optimizer": payload.get("optimizer"), "update_count": 0},
        load_optimizer=load_optimizer,
    )
    agent.model.eval()
    return agent, payload, cfg


@dataclass
class CheckpointManager:
    """Owns ``last.pt``, periodic snapshots and ``best.pt`` versioning."""

    directory: "str | os.PathLike[str]"
    keep: int = 5

    def __post_init__(self) -> None:
        self.directory = Path(self.directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.versions_dir = self.directory / "versions"
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.directory / "index.json"
        self._index: Dict[str, Any] = read_json(self.index_path, default={}) or {}
        self._index.setdefault("snapshots", [])
        self._index.setdefault("best", [])
        self._index.setdefault("next_version", 1)
        # Recover state from disk when resuming an existing run.
        best = read_json(self.directory / "best.json", default=None)
        self.best: Dict[str, Any] = best or {
            "success_rate": -1.0,
            "mean_time": float("inf"),
            "iteration": -1,
            "version": 0,
        }

    # -- paths -----------------------------------------------------------
    @property
    def last_path(self) -> Path:
        return self.directory / "last.pt"

    @property
    def best_path(self) -> Path:
        return self.directory / "best.pt"

    # -- saving ----------------------------------------------------------
    def save_last(self, payload: Dict[str, Any]) -> Path:
        return save_checkpoint(payload, self.last_path)

    def save_snapshot(self, payload: Dict[str, Any], iteration: int) -> Path:
        path = save_checkpoint(payload, self.directory / f"iter_{iteration:06d}.pt")
        snapshots: List[str] = [str(p) for p in sorted(self.directory.glob("iter_*.pt"))]
        excess = len(snapshots) - self.keep
        for stale in snapshots[: max(0, excess)]:
            try:
                os.remove(stale)
            except OSError:  # pragma: no cover
                pass
        self._index["snapshots"] = [Path(p).name for p in sorted(self.directory.glob("iter_*.pt"))]
        write_json(self.index_path, self._index)
        return path

    def is_better(self, success_rate: float, mean_time: float) -> bool:
        """Strict improvement: higher success rate, then lower completion time."""
        best_success = float(self.best.get("success_rate", -1.0))
        best_time = float(self.best.get("mean_time", float("inf")))
        if success_rate > best_success + 1e-9:
            return True
        if success_rate < best_success - 1e-9:
            return False
        if mean_time == mean_time and best_time == best_time:  # both not NaN
            return mean_time < best_time - 1e-9
        return False

    def save_best(self, payload: Dict[str, Any], evaluation: Dict[str, Any]) -> Optional[Path]:
        """Archive and promote a new best model. Returns the path if promoted."""
        success_rate = float(evaluation.get("success_rate", 0.0))
        mean_time = float(evaluation.get("mean_time", float("inf")))
        if not self.is_better(success_rate, mean_time):
            return None
        version = int(self._index.get("next_version", 1))
        iteration = int(payload.get("iteration", 0))
        archive = self.versions_dir / f"v{version:04d}_iter{iteration:06d}_success{success_rate:.3f}.pt"
        payload = dict(payload)
        payload["best"] = {
            "success_rate": success_rate,
            "mean_time": mean_time,
            "iteration": iteration,
            "version": version,
            "mean_efficiency": float(evaluation.get("mean_efficiency", float("nan"))),
        }
        save_checkpoint(payload, archive)
        save_checkpoint(payload, self.best_path)
        record = {
            "version": version,
            "iteration": iteration,
            "success_rate": success_rate,
            "mean_time": mean_time,
            "archive": archive.name,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self._index["next_version"] = version + 1
        self._index.setdefault("best", []).append(record)
        write_json(self.index_path, self._index)
        write_json(self.directory / "best.json", payload["best"])
        write_json(self.directory / "best_history.json", self._index["best"])
        self.best = dict(payload["best"])
        return archive

    def save_evaluation(self, evaluation: Dict[str, Any], iteration: int) -> Path:
        path = self.directory.parent / "eval" / f"iter_{iteration:06d}.json"
        write_json(path, evaluation)
        return path

    # -- reporting -------------------------------------------------------
    def history(self) -> List[Dict[str, Any]]:
        return list(self._index.get("best", []))

    def best_eval(self) -> Dict[str, Any]:
        return dict(self.best)

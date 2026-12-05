"""``northstar-benchmark``: measure simulator and neural-network throughput.

The simulator and the learner are profiled separately so bottlenecks are
attributable: environment steps/s (serial vs subprocess, 1..16 workers) and
policy samples/s (inference and PPO update) on every available device.
"""

from __future__ import annotations

import argparse
import os
import resource
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from northstar.config import TrainConfig, load_config
from northstar.rl.ppo import PPO
from northstar.rl.rollout import RolloutBuffer
from northstar.rl.vec_env import make_vec_env
from northstar.utils.device import hardware_summary
from northstar.utils.logging_utils import format_table, write_json
from northstar.utils.seeding import derive_seed

DEFAULT_CONFIG = "configs/train_default.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="northstar-benchmark",
        description="Measure environment and neural-network throughput.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default=None, help="config file providing env/ppo settings")
    parser.add_argument("--envs", nargs="+", type=int, default=[1, 4, 8, 16])
    parser.add_argument("--backends", nargs="+", default=["serial", "subprocess"], choices=["serial", "subprocess"])
    parser.add_argument("--steps", type=int, default=600, help="environment steps per configuration")
    parser.add_argument("--batch", type=int, default=2048, help="policy batch size")
    parser.add_argument("--update-samples", type=int, default=2048, help="samples per PPO update benchmark")
    parser.add_argument("--devices", nargs="+", default=None, help="devices to benchmark (default: available)")
    parser.add_argument("--json", default=None, help="write results as JSON")
    parser.add_argument("--skip-env", action="store_true")
    parser.add_argument("--skip-policy", action="store_true")
    return parser


def _sync(device: str) -> None:
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_envs(cfg: TrainConfig, counts: Sequence[int], backends: Sequence[str], steps: int) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for backend in backends:
        for count in counts:
            if count < 1:
                continue
            run_cfg = cfg.copy()
            run_cfg.num_envs = int(count)
            run_cfg.vec_backend = backend
            started = time.perf_counter()
            vec = make_vec_env(run_cfg, base_seed=derive_seed(cfg.seed, "bench"), seed_stream="bench")
            setup_seconds = time.perf_counter() - started
            try:
                vec.reset()
                rng = np.random.default_rng(derive_seed(cfg.seed, "bench", backend, count))
                actions = rng.integers(0, 4, size=(steps, count))
                for _ in range(min(32, steps)):  # warm-up
                    vec.step(actions[0])
                started = time.perf_counter()
                for index in range(steps):
                    vec.step(actions[index])
                elapsed = time.perf_counter() - started
            finally:
                vec.close()
            env_steps = steps * count
            results.append(
                {
                    "backend": backend,
                    "num_envs": count,
                    "steps": steps,
                    "elapsed_seconds": round(elapsed, 3),
                    "env_steps_per_second": round(env_steps / elapsed, 1),
                    "per_worker_steps_per_second": round(env_steps / elapsed / count, 1),
                    "startup_seconds": round(setup_seconds, 2),
                }
            )
            print(
                f"env  {backend:>10} x{count:<3d} {env_steps / elapsed:9.0f} steps/s "
                f"({env_steps / elapsed / count:7.0f}/worker)"
            )
    return results


def benchmark_policy(
    cfg: TrainConfig,
    devices: Sequence[str],
    obs_dim: int,
    batch: int,
    update_samples: int,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    rng = np.random.default_rng(0)
    observations = rng.standard_normal((batch, obs_dim)).astype(np.float32)
    num_envs = max(1, min(cfg.num_envs, update_samples))
    rollout_length = max(2, update_samples // num_envs)
    for device in devices:
        agent = PPO(cfg.ppo, obs_dim, 4, device=device)
        # -- inference ---------------------------------------------------
        for _ in range(8):
            agent.act(observations[: min(batch, 256)])
        _sync(device)
        started = time.perf_counter()
        rounds = 50
        for _ in range(rounds):
            agent.act(observations)
        _sync(device)
        inference_elapsed = time.perf_counter() - started
        inference_rate = batch * rounds / inference_elapsed

        # -- PPO update --------------------------------------------------
        buffer = RolloutBuffer(rollout_length, num_envs, obs_dim)
        for _ in range(rollout_length):
            buffer.add(
                observations[rng.integers(0, batch, size=num_envs)],
                rng.integers(0, 4, size=num_envs),
                np.full(num_envs, -1.4, dtype=np.float32),
                np.zeros(num_envs, dtype=np.float32),
                rng.standard_normal(num_envs).astype(np.float32),
                np.zeros(num_envs, dtype=bool),
                np.zeros(num_envs, dtype=bool),
            )
        buffer.compute_gae(cfg.ppo.gamma, cfg.ppo.gae_lambda, np.zeros(num_envs, dtype=np.float32))
        agent.update(buffer)
        _sync(device)
        started = time.perf_counter()
        agent.update(buffer)
        _sync(device)
        update_elapsed = max(1e-9, time.perf_counter() - started)
        samples = rollout_length * num_envs
        results.append(
            {
                "device": device,
                "batch": batch,
                "inference_samples_per_second": round(inference_rate, 1),
                "update_samples_per_second": round(samples / update_elapsed, 1),
                "update_seconds": round(update_elapsed, 3),
                "update_samples": samples,
                "parameters": agent.model.num_parameters,
            }
        )
        print(
            f"nn   {device:>10}          {inference_rate:9.0f} samples/s inference | "
            f"{samples / update_elapsed:8.0f} samples/s update"
        )
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    default_config = DEFAULT_CONFIG if os.path.exists(DEFAULT_CONFIG) else None
    cfg = load_config(args.config or default_config)
    if args.devices:
        devices = list(args.devices)
    else:
        devices = ["cpu"]
        if torch.backends.mps.is_available():
            devices.append("mps")
        if torch.cuda.is_available():
            devices.append("cuda")
    # Derive the real observation size from the environment configuration.
    from northstar.env.driving_env import DrivingEnv

    obs_dim = DrivingEnv(cfg.env, seed=0).observation_dim

    print("=" * 78)
    print("Northstar benchmarks")
    for key, value in hardware_summary().items():
        print(f"  {key:>14}: {value}")
    print(f"  {'obs_dim':>14}: {obs_dim}")
    print(f"  {'num_actions':>14}: 4")
    print("=" * 78)

    results: Dict[str, Any] = {
        "hardware": hardware_summary(),
        "config": {
            "obs_dim": obs_dim,
            "dt": cfg.env.dt,
            "num_envs": cfg.num_envs,
            "hidden_sizes": list(cfg.ppo.hidden_sizes),
        },
        "environment": [],
        "policy": [],
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1),
    }
    if not args.skip_env:
        results["environment"] = benchmark_envs(cfg, args.envs, args.backends, args.steps)
    if not args.skip_policy:
        results["policy"] = benchmark_policy(
            cfg, devices, obs_dim, args.batch, args.update_samples
        )

    print()
    if results["environment"]:
        rows = [
            [
                item["backend"],
                item["num_envs"],
                f"{item['env_steps_per_second']:.0f}",
                f"{item['per_worker_steps_per_second']:.0f}",
                f"{item['startup_seconds']:.2f}",
            ]
            for item in results["environment"]
        ]
        print(format_table(rows, ["backend", "envs", "steps/s", "steps/s/worker", "startup s"]))
    if results["policy"]:
        rows = [
            [
                item["device"],
                item["inference_samples_per_second"],
                item["update_samples_per_second"],
                item["parameters"],
            ]
            for item in results["policy"]
        ]
        print()
        print(format_table(rows, ["device", "inference samples/s", "update samples/s", "params"]))
    print()
    print(f"peak RSS: {results['peak_rss_mb']} MB")

    if args.json:
        write_json(args.json, results)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

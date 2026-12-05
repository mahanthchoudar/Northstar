"""``northstar-eval``: score a checkpoint on unseen maps and difficulty levels."""

from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, Optional, Sequence

from northstar.config import (
    DEVICES,
    MAP_PRESETS,
    ConfigError,
    EnvConfig,
    apply_overrides,
)
from northstar.env.driving_env import DrivingEnv
from northstar.eval.evaluator import Evaluator, write_evaluation
from northstar.training.checkpoint import CheckpointError, policy_from_checkpoint
from northstar.utils.device import resolve_device
from northstar.utils.logging_utils import format_table, get_logger, setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="northstar-eval",
        description="Evaluate a trained checkpoint on unseen random maps.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="checkpoint path (best.pt, last.pt, versions/*)")
    parser.add_argument("--episodes", type=int, default=25, help="episodes per difficulty")
    parser.add_argument(
        "--difficulties",
        nargs="+",
        default=["easy", "medium", "hard", "extreme"],
        choices=sorted(MAP_PRESETS),
    )
    parser.add_argument("--seed", type=int, default=None, help="evaluation seed (default: from checkpoint)")
    parser.add_argument("--device", default="auto", choices=DEVICES)
    parser.add_argument("--stochastic", action="store_true", help="sample actions instead of argmax")
    parser.add_argument("--out", default=None, help="JSON output path")
    parser.add_argument("--csv", default=None, help="CSV output path")
    parser.add_argument("--no-episodes", action="store_true", help="omit per-episode details from JSON")
    parser.add_argument(
        "--env-set",
        dest="env_overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override an environment key for evaluation, e.g. --env-set map.width=48",
    )
    parser.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error"])
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    logger = get_logger("cli.eval")

    try:
        device = resolve_device(args.device, benchmark=False, logger=logger)
        agent, payload, train_cfg = policy_from_checkpoint(args.model, device=device)
    except (CheckpointError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 2

    env_data = train_cfg.env.to_dict()
    if args.env_overrides:
        try:
            env_data = apply_overrides(env_data, args.env_overrides)
        except ConfigError as exc:
            logger.error("invalid --env-set: %s", exc)
            return 2
    try:
        env_cfg = EnvConfig.from_dict(env_data)
        env_cfg.validate()
    except ConfigError as exc:
        logger.error("invalid environment configuration: %s", exc)
        return 2

    probe = DrivingEnv(env_cfg, seed=0)
    if probe.observation_dim != agent.model.obs_dim:
        logger.error(
            "observation mismatch: model expects %d inputs but the environment produces %d; "
            "check the observation-related --env-set values",
            agent.model.obs_dim,
            probe.observation_dim,
        )
        return 2

    seed = args.seed if args.seed is not None else int(payload.get("config", {}).get("seed", 0))
    evaluator = Evaluator(
        env_cfg,
        seed=int(seed),
        deterministic=not args.stochastic,
        difficulties=args.difficulties,
    )
    logger.info(
        "evaluating %s on %s (%d episodes each, seed=%d, device=%s)",
        args.model,
        ", ".join(args.difficulties),
        args.episodes,
        seed,
        device,
    )
    result = evaluator.evaluate(
        agent,
        episodes=args.episodes,
        difficulties=args.difficulties,
        include_episodes=not args.no_episodes,
        model_path=args.model,
    )

    rows = []
    for difficulty, stats in result["by_difficulty"].items():
        rows.append(
            [
                difficulty,
                int(stats.get("episodes", 0)),
                _fmt(stats.get("success_rate"), ".3f"),
                _fmt(stats.get("collision_rate"), ".3f"),
                _fmt(stats.get("timeout_rate"), ".3f"),
                _fmt(stats.get("mean_time"), ".1f"),
                _fmt(stats.get("mean_path_length"), ".1f"),
                _fmt(stats.get("mean_efficiency"), ".3f"),
            ]
        )
    aggregate = result["aggregate"]
    rows.append(
        [
            "ALL",
            int(aggregate.get("episodes", 0)),
            _fmt(aggregate.get("success_rate"), ".3f"),
            _fmt(aggregate.get("collision_rate"), ".3f"),
            _fmt(aggregate.get("timeout_rate"), ".3f"),
            _fmt(aggregate.get("mean_time"), ".1f"),
            _fmt(aggregate.get("mean_path_length"), ".1f"),
            _fmt(aggregate.get("mean_efficiency"), ".3f"),
        ]
    )
    print()
    print(
        format_table(
            rows,
            [
                "difficulty",
                "episodes",
                "success",
                "collision",
                "timeout",
                "mean_time",
                "mean_path",
                "efficiency",
            ],
        )
    )
    print()

    out = args.out
    if out:
        csv_path = args.csv
        write_evaluation(result, out, csv_path)
        logger.info("wrote %s%s", out, f" and {csv_path}" if csv_path else "")
    return 0


def _fmt(value: Any, spec: str) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if number != number:
        return "n/a"
    return format(number, spec)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

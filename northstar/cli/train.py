"""``northstar-train``: run (or resume) a PPO training experiment."""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional, Sequence

from northstar.config import (
    DEVICES,
    VEC_BACKENDS,
    ConfigError,
    TrainConfig,
    load_config,
)
from northstar.training.checkpoint import CheckpointError
from northstar.training.run import RunLayout
from northstar.training.trainer import Trainer
from northstar.utils.logging_utils import get_logger, setup_logging

DEFAULT_CONFIG = os.path.join("configs", "train_default.yaml")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="northstar-train",
        description="Train a PPO driving agent on randomly generated maps.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default=None, help=f"YAML config file (default: {DEFAULT_CONFIG} if present)")
    parser.add_argument("--run-dir", default=None, help="root directory for experiment output")
    parser.add_argument("--run-name", default=None, help="experiment name (default: timestamp)")
    parser.add_argument("--iterations", type=int, default=None, help="total PPO iterations to reach")
    parser.add_argument("--num-envs", type=int, default=None, help="parallel environments")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, choices=DEVICES)
    parser.add_argument("--vec-backend", default=None, choices=VEC_BACKENDS)
    parser.add_argument("--resume", default=None, help="checkpoint to resume from (last.pt or best.pt)")
    parser.add_argument("--eval-episodes", type=int, default=None, help="episodes per difficulty per eval")
    parser.add_argument("--no-eval", action="store_true", help="disable periodic evaluation")
    parser.add_argument(
        "--experiments-dir",
        default=None,
        help="root for the experiment record (default: <run_dir>/../experiments)",
    )
    parser.add_argument(
        "--experiment-id", default=None, help="attach this session to an existing experiment"
    )
    parser.add_argument("--experiment-description", default=None, help="description stored in the report")
    parser.add_argument(
        "--no-experiment-log", action="store_true", help="disable the experiment record"
    )
    parser.add_argument("--log-level", default=None, choices=["debug", "info", "warning", "error"])
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override any config key, e.g. --set ppo.learning_rate=1e-4",
    )
    return parser


def configure(args: argparse.Namespace) -> TrainConfig:
    path = args.config
    if path is None and os.path.exists(DEFAULT_CONFIG):
        path = DEFAULT_CONFIG
    cfg = load_config(path, args.overrides)
    if args.run_dir:
        cfg.run_dir = args.run_dir
    if args.run_name:
        cfg.run_name = args.run_name
    if args.iterations is not None:
        cfg.iterations = args.iterations
    if args.num_envs is not None:
        cfg.num_envs = args.num_envs
    if args.seed is not None:
        cfg.seed = args.seed
    if args.device:
        cfg.device = args.device
    if args.vec_backend:
        cfg.vec_backend = args.vec_backend
    if args.resume:
        cfg.resume = args.resume
    if args.eval_episodes is not None:
        cfg.eval.episodes = args.eval_episodes
    if args.no_eval:
        cfg.eval.enabled = False
        cfg.eval.final_eval = False
    if args.experiments_dir:
        cfg.experiments_dir = args.experiments_dir
    if args.experiment_id:
        cfg.experiment_id = args.experiment_id
    if args.experiment_description is not None:
        cfg.experiment_description = args.experiment_description
    if args.no_experiment_log:
        cfg.record_experiments = False
    if args.log_level:
        cfg.log_level = args.log_level
    cfg.validate()
    return cfg


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = configure(args)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    # Resuming into a named run directory keeps the experiment's history,
    # metrics file and best-model records in one place.
    layout = RunLayout.create(
        cfg.run_dir, cfg.run_name, allow_existing=bool(cfg.resume) and bool(cfg.run_name)
    )
    setup_logging(cfg.log_level, log_file=str(layout.log_path))
    logger = get_logger("cli")
    from northstar.config import save_config

    save_config(cfg, str(layout.config_yaml))
    logger.info("config saved to %s", layout.config_yaml)

    trainer = Trainer(cfg, layout)
    try:
        summary = trainer.train()
    except CheckpointError as exc:
        logger.error("checkpoint error: %s", exc)
        return 3
    except (RuntimeError, ValueError) as exc:
        logger.exception("training failed: %s", exc)
        return 1

    logger.info("artefacts written under %s", summary["run_dir"])
    if summary.get("experiment_report"):
        logger.info("experiment report: %s", summary["experiment_report"])
    logger.info(
        "monitor live with: northstar-dashboard --run %s", summary["run_dir"]
    )
    logger.info(
        "watch the best model with: northstar-watch --model %s",
        os.path.join(summary["run_dir"], "checkpoints", "best.pt"),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

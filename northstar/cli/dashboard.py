"""``northstar-dashboard``: live training dashboard for a run directory."""

from __future__ import annotations

import argparse
import os
from typing import Optional, Sequence

from northstar.utils.logging_utils import get_logger, setup_logging

TRAIN_COMMAND = "northstar-train --config configs/train_default.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="northstar-dashboard",
        description="Live metrics dashboard for a training run (reads metrics.jsonl).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run", required=True, help="run directory produced by northstar-train")
    parser.add_argument("--width", type=int, default=1240)
    parser.add_argument("--height", type=int, default=820)
    parser.add_argument("--refresh", type=float, default=1.0, help="seconds between metric reloads")
    parser.add_argument("--once", action="store_true", help="render a single frame and exit")
    parser.add_argument("--frames", type=int, default=None, help="close after N frames")
    parser.add_argument("--headless", action="store_true", help="render without a window")
    parser.add_argument("--log-level", default="warning", choices=["debug", "info", "warning", "error"])
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    logger = get_logger("cli.dashboard")
    if not os.path.isdir(args.run):
        logger.error(
            "run directory not found: %s\nstart a run first: %s", args.run, TRAIN_COMMAND
        )
        return 2
    if args.headless or args.once:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    from northstar.viz.dashboard import run_dashboard

    run_dashboard(
        args.run,
        width=args.width,
        height=args.height,
        refresh_seconds=args.refresh,
        headless=args.headless,
        once=args.once,
        max_frames=args.frames,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

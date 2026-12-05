"""``northstar-watch``: watch one or more policies drive, side by side."""

from __future__ import annotations

import argparse
import os
from typing import List, Optional, Sequence

from northstar.config import DEVICES, MAP_PRESETS, TrainConfig
from northstar.training.checkpoint import policy_from_checkpoint
from northstar.utils.device import resolve_device
from northstar.utils.logging_utils import get_logger, setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="northstar-watch",
        description="Render one or more checkpoints driving on random maps.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", action="append", default=[], help="checkpoint path (repeat to compare)")
    parser.add_argument("--run", default=None, help="run directory; uses checkpoints/best.pt")
    parser.add_argument("--episodes", type=int, default=3, help="simultaneous episodes (grid rows)")
    parser.add_argument(
        "--layout",
        default="rows",
        choices=["rows", "columns"],
        help="stack episodes vertically or place them side by side",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--fps", type=int, default=30, help="simulation steps per second")
    parser.add_argument("--difficulty", default=None, choices=sorted(MAP_PRESETS), help="override map difficulty")
    parser.add_argument("--device", default="auto", choices=DEVICES)
    parser.add_argument("--no-rays", action="store_true", help="hide the LIDAR fan")
    parser.add_argument("--stochastic", action="store_true", help="sample actions instead of argmax")
    parser.add_argument("--width", type=int, default=1400)
    parser.add_argument("--height", type=int, default=880)
    parser.add_argument("--frames", type=int, default=None, help="close after N frames (testing)")
    parser.add_argument("--headless", action="store_true", help="run without a window (SDL dummy driver)")
    parser.add_argument("--log-level", default="warning", choices=["debug", "info", "warning", "error"])
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    logger = get_logger("cli.watch")

    paths: List[str] = list(args.model)
    if args.run:
        candidate = os.path.join(args.run, "checkpoints", "best.pt")
        if not os.path.exists(candidate):
            candidate = os.path.join(args.run, "checkpoints", "last.pt")
        paths.append(candidate)
    if not paths:
        logger.info("no checkpoint given: showing random actions for reference")

    if args.headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame  # imported after the SDL driver is chosen

    from northstar.viz.watch import Agent, run_viewer

    device = resolve_device(args.device, benchmark=False, logger=logger)
    agents: List[Agent] = []
    env_cfg = None
    for path in paths:
        agent_policy, _payload, cfg = policy_from_checkpoint(path, device=device)
        env_cfg = cfg.env if env_cfg is None else env_cfg
        agents.append(
            Agent(
                name=os.path.basename(os.path.dirname(os.path.dirname(path))) or os.path.basename(path),
                policy=agent_policy,
                deterministic=not args.stochastic,
            )
        )
    if not agents:
        from northstar.config import EnvConfig

        env_cfg = EnvConfig()
        agents = [Agent(name="random", policy=None)]
    assert env_cfg is not None

    summaries = run_viewer(
        agents,
        env_cfg,
        rows=args.episodes,
        seed=args.seed,
        fps=args.fps,
        width=args.width,
        height=args.height,
        show_rays=not args.no_rays,
        difficulty=args.difficulty,
        layout=args.layout,
        headless=args.headless,
        max_frames=args.frames,
        verbose=True,
    )
    if args.headless:
        print(f"viewer finished: {len(summaries)} episodes")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

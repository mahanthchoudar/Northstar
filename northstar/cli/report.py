"""``northstar-report``: rebuild an experiment report from stored data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from northstar.experiments.layout import ExperimentLayout, SessionLayout
from northstar.experiments.report import generate_report
from northstar.experiments.storage import read_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="northstar-report",
        description="Regenerate the Markdown report, analysis CSVs and charts of a session.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--session", help="path to experiments/<experiment>/sessions/<session>")
    target.add_argument("--experiment", help="path to experiments/<experiment> (all sessions)")
    return parser


def _session_from_path(path: str) -> SessionLayout:
    session_dir = Path(path).expanduser().resolve()
    if not session_dir.exists():
        raise FileNotFoundError(f"session directory not found: {session_dir}")
    experiment_dir = session_dir.parent.parent
    if not (experiment_dir / "metadata.json").exists():
        raise FileNotFoundError(
            f"{session_dir} does not look like a Northstar session "
            "(expected <experiment>/sessions/<session>)"
        )
    return SessionLayout(
        experiment_id=experiment_dir.name,
        session_id=session_dir.name,
        experiment_dir=experiment_dir,
        session_dir=session_dir,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.session:
            session = _session_from_path(args.session)
            summary = read_json(session.summary_path, default={}) or {}
            report = generate_report(session, summary)
            print(report)
            return 0

        experiment = ExperimentLayout.from_dir(args.experiment)
        sessions = experiment.sessions()
        if not sessions:
            print(f"no sessions under {experiment.experiment_dir}", file=sys.stderr)
            return 2
        for session in sessions:
            summary = read_json(session.summary_path, default={}) or {}
            report = generate_report(session, summary)
            print(report)
        return 0
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

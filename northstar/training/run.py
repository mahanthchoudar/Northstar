"""Experiment directory layout and metadata."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from northstar.config import TrainConfig
from northstar.utils.logging_utils import read_json, write_json


@dataclass
class RunLayout:
    """Filesystem layout of one experiment run."""

    run_dir: Path
    config_yaml: Path
    config_json: Path
    meta_path: Path
    metrics_path: Path
    log_path: Path
    summary_path: Path
    checkpoints_dir: Path
    eval_dir: Path

    @classmethod
    def create(
        cls, root: "str | Path", run_name: str = "", allow_existing: bool = False
    ) -> "RunLayout":
        """Create (or reuse, when resuming) an experiment directory."""
        root_path = Path(root).expanduser()
        name = run_name.strip() or time.strftime("%Y%m%d-%H%M%S")
        candidate = root_path / name
        if not (allow_existing and candidate.exists()):
            suffix = 1
            while candidate.exists() and any(candidate.iterdir()):
                candidate = root_path / f"{name}-{suffix}"
                suffix += 1
        candidate.mkdir(parents=True, exist_ok=True)
        layout = cls(
            run_dir=candidate,
            config_yaml=candidate / "config.yaml",
            config_json=candidate / "config.json",
            meta_path=candidate / "meta.json",
            metrics_path=candidate / "metrics.jsonl",
            log_path=candidate / "train.log",
            summary_path=candidate / "summary.json",
            checkpoints_dir=candidate / "checkpoints",
            eval_dir=candidate / "eval",
        )
        layout.eval_dir.mkdir(parents=True, exist_ok=True)
        layout.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        return layout

    @classmethod
    def from_existing(cls, run_dir: "str | Path") -> "RunLayout":
        run_path = Path(run_dir).expanduser()
        if not run_path.exists():
            raise FileNotFoundError(f"run directory not found: {run_path}")
        return cls(
            run_dir=run_path,
            config_yaml=run_path / "config.yaml",
            config_json=run_path / "config.json",
            meta_path=run_path / "meta.json",
            metrics_path=run_path / "metrics.jsonl",
            log_path=run_path / "train.log",
            summary_path=run_path / "summary.json",
            checkpoints_dir=run_path / "checkpoints",
            eval_dir=run_path / "eval",
        )

    def record_meta(self, cfg: TrainConfig, extra: Optional[Dict[str, Any]] = None) -> None:
        """Write run metadata, preserving the configuration of earlier sessions."""
        existing = read_json(self.meta_path, default={}) or {}
        history = list(existing.get("config_history", []))
        if existing.get("config"):
            history.append(
                {
                    "config": existing.get("config"),
                    "created": existing.get("created"),
                    "resumed_from": existing.get("resumed_from"),
                }
            )
        payload: Dict[str, Any] = {
            "run_dir": str(self.run_dir),
            "created": existing.get("created") or time.strftime("%Y-%m-%dT%H:%M:%S"),
            "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "config": cfg.to_dict(),
            "config_history": history[-10:],
        }
        if extra:
            payload.update(extra)
        write_json(self.meta_path, payload)
        write_json(self.config_json, cfg.to_dict())

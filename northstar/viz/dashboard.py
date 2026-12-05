"""Live training dashboard.

Reads ``metrics.jsonl`` (written by the trainer every iteration), the resolved
``config.json``, ``checkpoints/best.json`` and the latest evaluation file, then
draws charts. Nothing is shared with the training process except files, so the
dashboard can be opened, closed or run on a second screen at any time without
slowing learning down.
"""

from __future__ import annotations

import glob
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pygame

from northstar.utils.logging_utils import read_json, read_jsonl
from northstar.viz.render import (
    ACCENT,
    BACKGROUND,
    GOAL_EDGE,
    TEXT,
    TEXT_DIM,
    draw_panel,
    draw_sparkline,
    draw_text,
)

TITLE = (240, 244, 250)
CRASH = (248, 113, 113)


def _latest_eval(eval_dir: Path) -> Optional[Dict[str, Any]]:
    files = sorted(glob.glob(str(eval_dir / "iter_*.json")))
    if not files:
        return None
    return read_json(files[-1])


def _series(records: Sequence[Dict[str, Any]], key: str) -> List[float]:
    values = []
    for record in records:
        if record.get("type") != "iteration":
            continue
        value = record.get(key)
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


class DashboardState:
    """Loads and caches run artefacts."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.config = read_json(self.run_dir / "config.json", default={}) or {}
        self.best = read_json(self.run_dir / "checkpoints" / "best.json", default={}) or {}
        self.records: List[Dict[str, Any]] = []
        self._last_size = -1
        self._last_load = 0.0
        self._eval_cache: Optional[Dict[str, Any]] = None

    def refresh(self, force: bool = False, min_interval: float = 0.4) -> None:
        now = time.time()
        if not force and now - self._last_load < min_interval:
            return
        self._last_load = now
        try:
            size = self.metrics_path.stat().st_size
        except OSError:
            size = -1
        if size != self._last_size or force:
            self._last_size = size
            self.records = read_jsonl(self.metrics_path)
            self.best = read_json(self.run_dir / "checkpoints" / "best.json", default={}) or self.best
            self._eval_cache = _latest_eval(self.run_dir / "eval")

    @property
    def latest_eval(self) -> Optional[Dict[str, Any]]:
        return self._eval_cache

    def last_iteration(self) -> Optional[Dict[str, Any]]:
        for record in reversed(self.records):
            if record.get("type") == "iteration":
                return record
        return None


def _kpi(surface: pygame.Surface, rect: pygame.Rect, label: str, value: str, color=TITLE) -> None:
    draw_panel(surface, rect, label)
    draw_text(surface, value, (rect.x + 10, rect.y + 30), size=24, color=color, bold=True)


def render_frame(
    surface: pygame.Surface,
    state: DashboardState,
    paused: bool = False,
) -> None:
    width, height = surface.get_size()
    surface.fill(BACKGROUND)
    config = state.config or {}
    latest = state.last_iteration()
    iterations_target = int(config.get("iterations", 0) or 0)

    draw_text(surface, "Northstar · live training dashboard", (16, 12), size=20, bold=True, color=TITLE)
    draw_text(
        surface,
        str(state.run_dir),
        (16, 38),
        size=12,
        color=TEXT_DIM,
    )
    status = "WAITING FOR FIRST ITERATION"
    if latest:
        status = (
            f"iteration {latest.get('iteration')}/{iterations_target or '?'} · "
            f"steps {latest.get('total_steps')} · {float(latest.get('steps_per_second') or 0):.0f} steps/s · "
            f"envs {latest.get('num_envs')} ({latest.get('vec_backend')})"
        )
    draw_text(surface, status, (16, 54), size=13, color=ACCENT if latest else TEXT_DIM)
    draw_text(
        surface,
        "SPACE pause · R reload · ESC quit",
        (width - 240, 20),
        size=11,
        color=TEXT_DIM,
    )

    # KPI row
    kpi_top = 80
    kpi_h = 74
    labels = [
        ("success rate", latest.get("success_rate") if latest else None, GOAL_EDGE),
        ("collision rate", latest.get("collision_rate") if latest else None, CRASH),
        ("episode reward", latest.get("episode_reward") if latest else None, ACCENT),
        ("completion time", latest.get("completion_time") if latest else None, TEXT),
        ("distance travelled", latest.get("path_length") if latest else None, TEXT),
        ("best success", state.best.get("success_rate") if state.best else None, GOAL_EDGE),
    ]
    kpi_w = (width - 32 - 10 * (len(labels) - 1)) // len(labels)
    for index, (label, value, color) in enumerate(labels):
        rect = pygame.Rect(16 + index * (kpi_w + 10), kpi_top, kpi_w, kpi_h)
        text = "—" if value is None else f"{float(value):.2f}"
        if label == "completion time" and value is not None:
            text = f"{float(value):.1f}s"
        if label in ("distance travelled",) and value is not None:
            text = f"{float(value):.0f}m"
        _kpi(surface, rect, label, text, color)

    # Charts
    chart_top = kpi_top + kpi_h + 14
    charts = [
        ("episode reward", _series(state.records, "episode_reward"), ACCENT, None, None),
        ("success / collision rate", _series(state.records, "success_rate"), GOAL_EDGE, 0.0, 1.0),
        ("completion time (s)", _series(state.records, "completion_time"), TEXT, None, None),
        ("policy loss", _series(state.records, "policy_loss"), (147, 197, 253), None, None),
        ("value loss", _series(state.records, "value_loss"), (253, 186, 116), None, None),
        ("entropy", _series(state.records, "entropy"), (196, 181, 253), None, None),
    ]
    cols = 2
    chart_w = (width - 32 - 12) // cols
    chart_h = (height - chart_top - 88 - 12 * 2) // 3
    collision_series = _series(state.records, "collision_rate")
    for index, (title, values, color, minimum, maximum) in enumerate(charts):
        row, col = divmod(index, cols)
        rect = pygame.Rect(
            16 + col * (chart_w + 12),
            chart_top + row * (chart_h + 12),
            chart_w,
            chart_h,
        )
        draw_panel(surface, rect, title)
        inner = pygame.Rect(rect.x + 10, rect.y + 28, rect.width - 20, rect.height - 40)
        draw_sparkline(surface, inner, values, color=color, minimum=minimum, maximum=maximum)
        if title.startswith("success"):
            draw_sparkline(surface, inner, collision_series, color=CRASH, minimum=0.0, maximum=1.0, fill=False)

    # Footer: best model + evaluation table
    footer_top = height - 84
    draw_panel(surface, pygame.Rect(16, footer_top, width // 2 - 22, 72), "best model")
    if state.best:
        draw_text(
            surface,
            f"v{state.best.get('version')} · iteration {state.best.get('iteration')} · "
            f"success {float(state.best.get('success_rate', 0)):.3f} · "
            f"time {float(state.best.get('mean_time', float('nan'))):.1f}s",
            (26, footer_top + 28),
            size=13,
            color=TITLE,
        )
        draw_text(
            surface,
            str(Path(state.run_dir) / "checkpoints" / "best.pt"),
            (26, footer_top + 48),
            size=11,
            color=TEXT_DIM,
        )
    else:
        draw_text(surface, "no best model yet", (26, footer_top + 28), size=13, color=TEXT_DIM)

    draw_panel(surface, pygame.Rect(width // 2 + 10, footer_top, width // 2 - 26, 72), "latest evaluation")
    evaluation = state.latest_eval
    if evaluation:
        parts = []
        for difficulty, stats in list(evaluation.get("by_difficulty", {}).items())[:4]:
            success = stats.get("success_rate")
            parts.append(
                f"{difficulty} {float(success):.2f}" if isinstance(success, (int, float)) else f"{difficulty} —"
            )
        draw_text(surface, "  ".join(parts), (width // 2 + 20, footer_top + 28), size=13, color=TITLE)
        draw_text(
            surface,
            f"episodes/difficulty {evaluation.get('aggregate', {}).get('episodes_per_difficulty')}",
            (width // 2 + 20, footer_top + 48),
            size=11,
            color=TEXT_DIM,
        )
    else:
        draw_text(surface, "no evaluation yet", (width // 2 + 20, footer_top + 28), size=13, color=TEXT_DIM)

    if paused:
        draw_text(surface, "PAUSED", (width - 110, 40), size=14, bold=True, color=ACCENT)


def run_dashboard(
    run_dir: str | Path,
    width: int = 1240,
    height: int = 820,
    refresh_seconds: float = 1.0,
    headless: bool = False,
    once: bool = False,
    max_frames: Optional[int] = None,
) -> None:
    """Open the live dashboard window (or render a single frame in headless mode)."""
    if headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    pygame.display.set_caption("Northstar · training dashboard")
    screen = pygame.display.set_mode((width, height))
    clock = pygame.time.Clock()
    state = DashboardState(run_dir)
    state.refresh(force=True)
    paused = False
    running = True
    frames = 0
    last_auto_refresh = 0.0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    state.refresh(force=True)

        now = time.time()
        if not paused and (once or now - last_auto_refresh >= refresh_seconds):
            state.refresh(force=True)
            last_auto_refresh = now

        render_frame(screen, state, paused=paused)
        pygame.display.flip()
        clock.tick(20)
        frames += 1
        if once or (max_frames is not None and frames >= max_frames):
            running = False

    pygame.quit()

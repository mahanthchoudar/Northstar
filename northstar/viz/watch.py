"""Multi-car viewer: watch several policies drive, optionally side by side.

Used by ``northstar-watch``. Each grid column is one agent (e.g. a checkpoint
from iteration 50 vs the best model), each grid row is an individual episode.
Rows share the same map across agents so comparisons are fair.

Rendering runs in its own process; it loads checkpoints read-only and never
touches the training loop. ``--headless`` drives the same code path with SDL's
dummy video driver, which is what the automated tests exercise.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pygame

from northstar.config import EnvConfig, map_config_for_difficulty
from northstar.env.driving_env import DrivingEnv
from northstar.sim.mapgen import GameMap
from northstar.utils.seeding import derive_seed
from northstar.viz.render import (
    ACCENT,
    BACKGROUND,
    TEXT,
    TEXT_DIM,
    WorldRenderer,
    draw_text,
)

MARGIN = 8
HEADER_HEIGHT = 56
HOLD_SECONDS = 0.9


@dataclass
class Agent:
    """One policy shown in a column."""

    name: str
    policy: Any = None  # Any object with .act(obs_batch, deterministic=...)
    deterministic: bool = True


@dataclass
class Cell:
    """One agent driving on one map."""

    env: DrivingEnv
    renderer: WorldRenderer
    obs: np.ndarray
    total_reward: float = 0.0
    steps: int = 0
    done: bool = False
    summary: Optional[Dict[str, Any]] = None
    finished_at: float = 0.0
    status: str = ""

    def reset_episode(self, map_seed: int, rect: pygame.Rect) -> None:
        self.obs, _info = self.env.reset(map_seed=map_seed)
        self.renderer = WorldRenderer(rect, self.env.game_map, show_rays=self.renderer.show_rays)
        self.total_reward = 0.0
        self.steps = 0
        self.done = False
        self.summary = None
        self.status = ""


def _grid_rects(width: int, height: int, rows: int, cols: int) -> List[List[pygame.Rect]]:
    available_w = width - MARGIN * (cols + 1)
    available_h = height - HEADER_HEIGHT - MARGIN * (rows + 1)
    cell_w = max(120, available_w // max(1, cols))
    cell_h = max(120, available_h // max(1, rows))
    rects: List[List[pygame.Rect]] = []
    for row in range(rows):
        row_rects = []
        for col in range(cols):
            row_rects.append(
                pygame.Rect(
                    MARGIN + col * (cell_w + MARGIN),
                    HEADER_HEIGHT + MARGIN + row * (cell_h + MARGIN),
                    cell_w,
                    cell_h,
                )
            )
        rects.append(row_rects)
    return rects


def _action(policy: Any, obs: np.ndarray, deterministic: bool, rng: np.random.Generator) -> int:
    if policy is None:
        return int(rng.integers(0, 4))
    batch = np.asarray(obs, dtype=np.float32)[None, :]
    result = policy.act(batch, deterministic=deterministic)
    return int(result["actions"][0])


def run_viewer(
    agents: Sequence[Agent],
    env_cfg: EnvConfig,
    rows: int = 3,
    seed: int = 0,
    fps: int = 30,
    width: int = 1400,
    height: int = 880,
    show_rays: bool = True,
    difficulty: Optional[str] = None,
    layout: str = "rows",
    headless: bool = False,
    max_frames: Optional[int] = None,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Open the viewer; returns the episode summaries that were displayed.

    ``layout`` controls which screen axis lists episodes. ``rows`` stacks
    episodes vertically and puts agents in columns (the default); ``columns``
    puts episodes side by side and stacks agents vertically.
    """
    if not agents:
        raise ValueError("at least one agent is required")
    if layout not in ("rows", "columns"):
        raise ValueError(f"layout must be 'rows' or 'columns', got {layout!r}")
    rows = max(1, int(rows))
    episodes_first = layout == "columns"
    cfg = env_cfg
    if difficulty and difficulty != "custom":
        from dataclasses import replace

        cfg = replace(env_cfg, map=map_config_for_difficulty(env_cfg.map, difficulty))

    pygame.init()
    flags = 0
    screen = pygame.display.set_mode((width, height), flags)
    pygame.display.set_caption("Northstar · policy viewer")
    clock = pygame.time.Clock()
    rng = np.random.default_rng(seed)
    grid_rows = rows if not episodes_first else len(agents)
    grid_cols = len(agents) if not episodes_first else rows
    rects = _grid_rects(width, height, grid_rows, grid_cols)

    def cell_rect(agent_index: int, episode: int) -> pygame.Rect:
        """Screen rectangle for one agent on one episode."""
        if episodes_first:
            return rects[agent_index][episode]
        return rects[episode][agent_index]

    cells: List[List[Cell]] = []
    for col, agent in enumerate(agents):
        column: List[Cell] = []
        for row in range(rows):
            env = DrivingEnv(cfg, seed=derive_seed(seed, "watch-env", col, row))
            map_seed = derive_seed(seed, "watch-map", row, 0)
            obs, _info = env.reset(map_seed=map_seed)
            renderer = WorldRenderer(cell_rect(col, row), env.game_map, show_rays=show_rays)
            column.append(Cell(env=env, renderer=renderer, obs=obs))
        cells.append(column)

    map_index = [0] * rows
    summaries: List[Dict[str, Any]] = []
    paused = False
    frame_count = 0
    running = True
    seed_offset = 0

    def reset_row(row: int, new_maps: bool = False) -> None:
        if new_maps:
            map_index[row] += 1
        map_seed = derive_seed(seed + seed_offset, "watch-map", row, map_index[row])
        for col in range(len(agents)):
            cells[col][row].reset_episode(map_seed, cell_rect(col, row))

    while running:
        now = time.perf_counter()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    seed_offset += 1
                    for row in range(rows):
                        reset_row(row, new_maps=True)

        if not paused:
            for col, agent in enumerate(agents):
                for row in range(rows):
                    cell = cells[col][row]
                    if cell.done:
                        continue
                    action = _action(agent.policy, cell.obs, agent.deterministic, rng)
                    obs, reward, terminated, truncated, info = cell.env.step(action)
                    cell.obs = obs
                    cell.total_reward += reward
                    cell.steps += 1
                    if terminated or truncated:
                        summary = dict(info.get("episode", {}))
                        summary["agent"] = agent.name
                        summary["row"] = row
                        cell.summary = summary
                        cell.done = True
                        cell.status = (
                            "CRASH"
                            if summary.get("collision")
                            else "GOAL"
                            if summary.get("success")
                            else "TIME"
                        )
                        cell.finished_at = now
                        summaries.append(summary)
                        if verbose:
                            print(
                                f"[{agent.name}] row {row}: status={cell.status} "
                                f"steps={summary.get('steps')} "
                                f"reward={summary.get('reward', 0.0):.2f} "
                                f"time={summary.get('time', 0.0):.1f}s"
                            )
            # Advance a row once every agent has finished on it.
            for row in range(rows):
                row_cells = [cells[col][row] for col in range(len(agents))]
                if all(cell.done for cell in row_cells):
                    if now - max(cell.finished_at for cell in row_cells) >= HOLD_SECONDS:
                        reset_row(row, new_maps=True)

        screen.fill(BACKGROUND)
        draw_text(
            screen,
            "Northstar · autonomous driving viewer",
            (MARGIN + 4, 12),
            size=18,
            bold=True,
        )
        total_steps = sum(cell.steps for column in cells for cell in column)
        draw_text(
            screen,
            f"agents={len(agents)} episodes={rows} layout={layout} fps={fps} steps={total_steps} "
            f"seed={seed + seed_offset} | SPACE pause · R new maps · ESC quit"
            + (" · PAUSED" if paused else ""),
            (MARGIN + 4, 34),
            size=12,
            color=TEXT_DIM,
        )

        for col, agent in enumerate(agents):
            for row in range(rows):
                cell = cells[col][row]
                world = cell.env.world
                assert world is not None
                distance = world.distance_to_goal()
                hud = [
                    f"steps {cell.steps}  d {distance:5.1f}m  v {world.state.speed:4.1f}m/s",
                    f"reward {cell.total_reward:6.2f}",
                ]
                if cell.summary:
                    hud.append(
                        f"time {cell.summary.get('time', 0.0):5.1f}s  "
                        f"path {cell.summary.get('path_length', 0.0):5.1f}m"
                    )
                cell.renderer.draw(
                    screen,
                    world,
                    sensor_distances=world.scan() if show_rays else None,
                    title=f"{agent.name} · ep {row + 1}",
                    hud_lines=hud,
                    status=cell.status,
                    crashed=bool(cell.summary and cell.summary.get("collision")),
                    success=bool(cell.summary and cell.summary.get("success")),
                )
        pygame.display.flip()
        clock.tick(fps)
        frame_count += 1
        if max_frames is not None and frame_count >= max_frames:
            running = False

    for column in cells:
        for cell in column:
            cell.env.world = None
    pygame.quit()
    return summaries

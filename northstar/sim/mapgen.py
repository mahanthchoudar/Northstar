"""Random map generation with guaranteed-solvable start/goal pairs.

Three generators are available:

``scatter``
    Random axis-aligned obstacle rectangles, rejection-sampled to keep gaps
    navigable. Difficulty grows with the obstacle count.
``maze``
    Recursive-backtracker maze over an ``n x n`` cell grid, walls as
    rectangles. Difficulty grows with the number of cells (more, narrower
    corridors).
``mixed``
    A maze with a fraction of interior walls removed, producing loops and open
    plazas -- the most varied layout for generalisation testing.

Every map is validated with a coarse occupancy grid: a breadth-first search
from the start must reach the goal for a disc of the car's width, so maps are
always solvable. Generation is fully deterministic given the seed.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from northstar.config import MapConfig
from northstar.sim.geometry import (
    obb_vs_boxes,
    point_blocked,
    segment_bounds,
    segments_from_boxes,
    wrap_angle,
)

#: Resolution of the coarse grid used for placement and reachability checks.
GRID_RES = 0.5

#: Extra clearance (m) beyond the car's half-width required for a corridor to
#: count as passable during reachability checks.
PATH_CLEARANCE = 0.15


class MapGenerationError(RuntimeError):
    """Raised when no solvable map could be produced for a configuration."""


@dataclass
class GameMap:
    """Immutable description of one generated map."""

    width: float
    height: float
    walls: np.ndarray  # (N, 4) axis-aligned boxes [x0, y0, x1, y1]
    start: Tuple[float, float, float]  # x, y, heading
    goal: Tuple[float, float]
    goal_radius: float
    difficulty: str
    generator: str
    seed: int
    segments: np.ndarray = field(default=None)  # type: ignore[assignment]
    seg_bounds: np.ndarray = field(default=None)  # type: ignore[assignment]
    wall_bounds: np.ndarray = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.segments is None:
            self.segments = segments_from_boxes(self.walls)
        if self.seg_bounds is None:
            self.seg_bounds = segment_bounds(self.segments)
        if self.wall_bounds is None:
            self.wall_bounds = np.stack(
                [
                    self.walls[:, 0],
                    self.walls[:, 1],
                    self.walls[:, 2],
                    self.walls[:, 3],
                ],
                axis=1,
            ) if self.walls.size else np.zeros((0, 4))

    # -- convenience -----------------------------------------------------
    @property
    def num_walls(self) -> int:
        return int(self.walls.shape[0])

    @property
    def diagonal(self) -> float:
        return math.hypot(self.width, self.height)

    def collides(
        self,
        x: float,
        y: float,
        heading: float,
        length: float,
        width: float,
        radius: Optional[float] = None,
    ) -> bool:
        """True if an oriented box at ``(x, y, heading)`` intersects a wall."""
        r = radius if radius is not None else math.hypot(length, width) * 0.5
        nearby = self.walls[
            (self.walls[:, 2] >= x - r)
            & (self.walls[:, 0] <= x + r)
            & (self.walls[:, 3] >= y - r)
            & (self.walls[:, 1] <= y + r)
        ] if self.num_walls else self.walls
        if nearby.size == 0:
            return False
        return bool(obb_vs_boxes(x, y, heading, length, width, nearby).any())

    def is_free_point(self, x: float, y: float, inflate: float = 0.0) -> bool:
        return not point_blocked(x, y, self.walls, inflate)

    def summary(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "num_walls": self.num_walls,
            "start": list(self.start),
            "goal": list(self.goal),
            "goal_radius": self.goal_radius,
            "difficulty": self.difficulty,
            "generator": self.generator,
            "seed": self.seed,
        }


# ---------------------------------------------------------------------------
# Wall construction
# ---------------------------------------------------------------------------


def _boundary_walls(cfg: MapConfig) -> List[List[float]]:
    if not cfg.boundary:
        return []
    t = cfg.border_thickness
    w, h = cfg.width, cfg.height
    return [
        [0.0, 0.0, w, t],  # bottom
        [0.0, h - t, w, h],  # top
        [0.0, 0.0, t, h],  # left
        [w - t, 0.0, w, h],  # right
    ]


def _maze_walls(cfg: MapConfig, rng: np.random.Generator, open_ratio: float) -> List[List[float]]:
    n = int(cfg.maze_cells)
    t = cfg.border_thickness
    thickness = cfg.wall_thickness
    cell_w = (cfg.width - 2.0 * t) / n
    cell_h = (cfg.height - 2.0 * t) / n

    vertical = np.ones((max(n - 1, 0), n), dtype=bool)  # between (i,j) and (i+1,j)
    horizontal = np.ones((n, max(n - 1, 0)), dtype=bool)  # between (i,j) and (i,j+1)
    visited = np.zeros((n, n), dtype=bool)
    visited[0, 0] = True
    stack = [(0, 0)]
    while stack:
        i, j = stack[-1]
        neighbours = []
        if i > 0 and not visited[i - 1, j]:
            neighbours.append((i - 1, j, "v", (i - 1, j)))
        if i < n - 1 and not visited[i + 1, j]:
            neighbours.append((i + 1, j, "v", (i, j)))
        if j > 0 and not visited[i, j - 1]:
            neighbours.append((i, j - 1, "h", (i, j - 1)))
        if j < n - 1 and not visited[i, j + 1]:
            neighbours.append((i, j + 1, "h", (i, j)))
        if not neighbours:
            stack.pop()
            continue
        ni, nj, kind, key = neighbours[int(rng.integers(len(neighbours)))]
        if kind == "v":
            vertical[key[0], key[1]] = False
        else:
            horizontal[key[0], key[1]] = False
        visited[ni, nj] = True
        stack.append((ni, nj))

    # Remove extra interior walls to create loops / open plazas.
    if open_ratio > 0 and vertical.size:
        vertical &= rng.random(vertical.shape) >= open_ratio
    if open_ratio > 0 and horizontal.size:
        horizontal &= rng.random(horizontal.shape) >= open_ratio

    walls: List[List[float]] = []
    half_t = thickness * 0.5
    for i in range(vertical.shape[0] if vertical.size else 0):
        for j in range(n):
            if not vertical[i, j]:
                continue
            x_center = t + (i + 1) * cell_w
            y0 = max(t, t + j * cell_h - half_t)
            y1 = min(cfg.height - t, t + (j + 1) * cell_h + half_t)
            walls.append([x_center - half_t, y0, x_center + half_t, y1])
    for i in range(n):
        for j in range(horizontal.shape[1] if horizontal.size else 0):
            if not horizontal[i, j]:
                continue
            y_center = t + (j + 1) * cell_h
            x0 = max(t, t + i * cell_w - half_t)
            x1 = min(cfg.width - t, t + (i + 1) * cell_w + half_t)
            walls.append([x0, y_center - half_t, x1, y_center + half_t])
    return walls


def _scatter_walls(cfg: MapConfig, rng: np.random.Generator, count: int) -> List[List[float]]:
    walls: List[List[float]] = []
    margin = cfg.border_thickness + cfg.obstacle_margin
    min_x, max_x = margin, cfg.width - margin
    min_y, max_y = margin, cfg.height - margin
    if max_x <= min_x or max_y <= min_y:
        return walls
    lo, hi = cfg.obstacle_size
    attempts = 0
    max_attempts = max(200, count * 60)
    placed = np.zeros((0, 4))
    while len(walls) < count and attempts < max_attempts:
        attempts += 1
        w = float(rng.uniform(lo, hi))
        h = float(rng.uniform(lo, hi))
        limit_x = max(min_x, max_x - w)
        limit_y = max(min_y, max_y - h)
        x0 = float(rng.uniform(min_x, limit_x))
        y0 = float(rng.uniform(min_y, limit_y))
        box = np.array([[x0, y0, x0 + w, y0 + h]])
        if placed.shape[0]:
            inflated = placed.copy()
            inflated[:, 0] -= cfg.obstacle_margin
            inflated[:, 1] -= cfg.obstacle_margin
            inflated[:, 2] += cfg.obstacle_margin
            inflated[:, 3] += cfg.obstacle_margin
            overlaps = (
                (box[0, 0] < inflated[:, 2])
                & (box[0, 2] > inflated[:, 0])
                & (box[0, 1] < inflated[:, 3])
                & (box[0, 3] > inflated[:, 1])
            )
            if overlaps.any():
                continue
        walls.append([box[0, 0], box[0, 1], box[0, 2], box[0, 3]])
        placed = np.vstack([placed, box])
    return walls


def build_walls(cfg: MapConfig, rng: np.random.Generator, attempt: int = 0) -> np.ndarray:
    """Build the wall array for one generation attempt."""
    walls: List[List[float]] = list(_boundary_walls(cfg))
    if cfg.generator == "scatter":
        count = max(0, int(round(cfg.num_obstacles * (0.75**attempt))))
        walls.extend(_scatter_walls(cfg, rng, count))
    elif cfg.generator == "maze":
        open_ratio = min(0.85, cfg.open_ratio + 0.2 * attempt)
        walls.extend(_maze_walls(cfg, rng, open_ratio))
    elif cfg.generator == "mixed":
        open_ratio = min(0.85, cfg.open_ratio + 0.2 * attempt)
        walls.extend(_maze_walls(cfg, rng, max(open_ratio, 0.15 + 0.2 * attempt)))
        walls.extend(_scatter_walls(cfg, rng, max(0, int(cfg.num_obstacles * (0.6**attempt)))))
    else:  # pragma: no cover - guarded by config validation
        raise MapGenerationError(f"unknown generator {cfg.generator!r}")
    if not walls:
        return np.zeros((0, 4), dtype=np.float64)
    return np.asarray(walls, dtype=np.float64)


# ---------------------------------------------------------------------------
# Occupancy, connectivity and placement
# ---------------------------------------------------------------------------


def occupancy_grid(
    walls: np.ndarray, width: float, height: float, inflate: float, res: float = GRID_RES
) -> np.ndarray:
    """Boolean grid (``True`` = blocked) of cells within ``inflate`` of a wall."""
    nx = int(math.ceil(width / res))
    ny = int(math.ceil(height / res))
    blocked = np.zeros((ny, nx), dtype=bool)
    if walls.size == 0:
        return blocked
    x0 = np.clip(np.floor((walls[:, 0] - inflate) / res).astype(int), 0, nx)
    x1 = np.clip(np.ceil((walls[:, 2] + inflate) / res).astype(int), 0, nx)
    y0 = np.clip(np.floor((walls[:, 1] - inflate) / res).astype(int), 0, ny)
    y1 = np.clip(np.ceil((walls[:, 3] + inflate) / res).astype(int), 0, ny)
    for i in range(walls.shape[0]):
        blocked[y0[i] : y1[i], x0[i] : x1[i]] = True
    return blocked


def flood_fill(free: np.ndarray, seed_cell: Tuple[int, int]) -> np.ndarray:
    """4-connected flood fill on a boolean ``free`` grid."""
    ny, nx = free.shape
    visited = np.zeros_like(free, dtype=bool)
    sy, sx = int(seed_cell[0]), int(seed_cell[1])
    if not (0 <= sy < ny and 0 <= sx < nx) or not free[sy, sx]:
        return visited
    visited[sy, sx] = True
    queue = deque([(sy, sx)])
    while queue:
        y, x = queue.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yy, xx = y + dy, x + dx
            if 0 <= yy < ny and 0 <= xx < nx and free[yy, xx] and not visited[yy, xx]:
                visited[yy, xx] = True
                queue.append((yy, xx))
    return visited


def _cell_center(cell: Tuple[int, int], res: float = GRID_RES) -> Tuple[float, float]:
    return ((cell[1] + 0.5) * res, (cell[0] + 0.5) * res)


def _place_start_goal(
    cfg: MapConfig,
    walls: np.ndarray,
    rng: np.random.Generator,
    car_width: float,
) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float]]]:
    """Sample a reachable start/goal pair with clearance for the car."""
    place_blocked = occupancy_grid(walls, cfg.width, cfg.height, cfg.start_clearance)
    path_blocked = occupancy_grid(
        walls, cfg.width, cfg.height, car_width * 0.5 + PATH_CLEARANCE
    )
    free_place = ~place_blocked
    free_path = ~path_blocked
    candidates = np.argwhere(free_place & free_path)
    if candidates.shape[0] < 2:
        return None

    order = rng.permutation(candidates.shape[0])
    for idx in order[: min(24, candidates.shape[0])]:
        start_cell = (int(candidates[idx, 0]), int(candidates[idx, 1]))
        reachable = flood_fill(free_path, start_cell)
        reachable &= free_place
        reachable[start_cell] = True
        cells = np.argwhere(reachable)
        if cells.shape[0] < 2:
            continue
        start_xy = _cell_center(start_cell)
        dists = np.hypot(
            (cells[:, 1] + 0.5) * GRID_RES - start_xy[0],
            (cells[:, 0] + 0.5) * GRID_RES - start_xy[1],
        )
        good = cells[dists >= cfg.start_goal_min_dist]
        if good.shape[0] == 0:
            # Relax: take the far end of the reachable set instead of failing.
            good = cells[np.argsort(dists)[-max(1, cells.shape[0] // 10):]]
        goal_cell = good[int(rng.integers(good.shape[0]))]
        goal_xy = _cell_center((int(goal_cell[0]), int(goal_cell[1])))
        if math.hypot(goal_xy[0] - start_xy[0], goal_xy[1] - start_xy[1]) < cfg.goal_radius * 1.5:
            continue
        if cfg.heading_mode == "goal":
            heading = math.atan2(goal_xy[1] - start_xy[1], goal_xy[0] - start_xy[0])
        else:
            heading = wrap_angle(float(rng.uniform(-math.pi, math.pi)))
        return (start_xy[0], start_xy[1], heading), goal_xy
    return None


def _fallback_map(cfg: MapConfig, seed: int, car_width: float) -> GameMap:
    """Last-resort map: boundary only, start and goal on a clear horizontal line."""
    walls = np.asarray(_boundary_walls(cfg), dtype=np.float64)
    if walls.size == 0:
        walls = np.zeros((0, 4), dtype=np.float64)
    inset = max(cfg.border_thickness, car_width * 0.5) + 1.5
    y_mid = cfg.height * 0.5
    x_start = inset + 1.0
    x_goal = max(x_start + 2.0, cfg.width - inset - 1.0)
    heading = 0.0
    goal_radius = cfg.goal_radius
    return GameMap(
        width=cfg.width,
        height=cfg.height,
        walls=walls,
        start=(x_start, y_mid, heading),
        goal=(x_goal, y_mid),
        goal_radius=goal_radius,
        difficulty=cfg.difficulty,
        generator="fallback",
        seed=seed,
    )


def generate_map(
    cfg: MapConfig, seed: int, car_width: float = 2.0, car_length: float = 4.4
) -> GameMap:
    """Generate a solvable map deterministically from ``seed``."""
    base = int(seed) % (2**63 - 1)
    last_error: Optional[Exception] = None
    for attempt in range(6):
        rng = np.random.default_rng((base + attempt * 7919) % (2**63 - 1))
        try:
            walls = build_walls(cfg, rng, attempt)
        except Exception as exc:  # pragma: no cover - defensive
            last_error = exc
            continue
        placed = _place_start_goal(cfg, walls, rng, car_width)
        if placed is None:
            continue
        start, goal = placed
        game_map = GameMap(
            width=cfg.width,
            height=cfg.height,
            walls=walls,
            start=start,
            goal=goal,
            goal_radius=cfg.goal_radius,
            difficulty=cfg.difficulty,
            generator=cfg.generator,
            seed=int(seed),
        )
        # Final safety net: the car must not spawn inside a wall.
        if game_map.collides(start[0], start[1], start[2], car_length, car_width):
            continue
        return game_map
    if last_error is not None:
        raise MapGenerationError(f"failed to generate map (seed={seed}): {last_error}")
    return _fallback_map(cfg, int(seed), car_width)

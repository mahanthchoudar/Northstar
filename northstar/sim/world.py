"""The physical world: one map, one car, collision handling and sensors.

``World`` is the deterministic simulation core. It knows nothing about
rewards, observations or neural networks -- it only integrates the vehicle,
reports whether it hit a wall, and exposes a LIDAR-style scan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from northstar.config import CarConfig, ObservationConfig
from northstar.sim.car import CarModel, CarState
from northstar.sim.geometry import boxes_within, obb_vs_boxes, raycast
from northstar.sim.mapgen import GameMap


class SensorRig:
    """Configurable LIDAR-style range sensor."""

    def __init__(self, cfg: ObservationConfig) -> None:
        self.cfg = cfg
        num = int(cfg.num_rays)
        if num <= 0:
            self.rel_angles = np.zeros(0, dtype=np.float64)
        elif cfg.ray_fov_deg >= 360.0:
            self.rel_angles = np.linspace(
                -math.pi, math.pi, num, endpoint=False, dtype=np.float64
            )
        else:
            half = math.radians(cfg.ray_fov_deg) * 0.5
            if num == 1:
                self.rel_angles = np.zeros(1, dtype=np.float64)
            else:
                self.rel_angles = np.linspace(-half, half, num, dtype=np.float64)

    @property
    def num_rays(self) -> int:
        return int(self.rel_angles.shape[0])

    @property
    def range(self) -> float:
        return float(self.cfg.sensor_range)

    def directions(self, heading: float) -> np.ndarray:
        angles = self.rel_angles + heading
        return np.stack([np.cos(angles), np.sin(angles)], axis=1)

    def scan(self, state: CarState, game_map: GameMap) -> np.ndarray:
        """Distances (metres) to the nearest wall for every ray."""
        if self.num_rays == 0:
            return np.zeros(0, dtype=np.float64)
        distances, _ = raycast(
            (state.x, state.y),
            self.directions(state.heading),
            game_map.segments,
            self.range,
            seg_bounds=game_map.seg_bounds,
        )
        return distances


@dataclass
class StepResult:
    collision: bool
    moved_distance: float
    substeps: int
    yaw_rate: float = 0.0


class World:
    """Physics world coupling a car to a generated map."""

    def __init__(
        self,
        game_map: GameMap,
        car_cfg: CarConfig,
        obs_cfg: ObservationConfig,
        dt: float = 0.1,
        substeps: int = 4,
    ) -> None:
        self.map = game_map
        self.car_cfg = car_cfg
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.car = CarModel(car_cfg)
        self.sensors = SensorRig(obs_cfg)
        self.state = CarState()
        self.collision = False

    # -- lifecycle -------------------------------------------------------
    def reset(self, start: Optional[Tuple[float, float, float]] = None) -> CarState:
        x, y, heading = start if start is not None else self.map.start
        self.state = CarState(x=float(x), y=float(y), heading=float(heading), speed=0.0)
        self.collision = False
        return self.state

    # -- queries ---------------------------------------------------------
    def distance_to_goal(self) -> float:
        gx, gy = self.map.goal
        return math.hypot(gx - self.state.x, gy - self.state.y)

    def goal_reached(self) -> bool:
        return self.distance_to_goal() <= self.map.goal_radius

    def scan(self) -> np.ndarray:
        return self.sensors.scan(self.state, self.map)

    def nearby_walls(self, radius: Optional[float] = None) -> np.ndarray:
        r = radius if radius is not None else self.car.circumradius
        if not self.map.num_walls:
            return self.map.walls
        mask = boxes_within(self.state.x, self.state.y, r, self.map.walls)
        return self.map.walls[mask]

    def collides(self) -> bool:
        nearby = self.nearby_walls()
        if nearby.size == 0:
            return False
        return bool(
            obb_vs_boxes(
                self.state.x,
                self.state.y,
                self.state.heading,
                self.car_cfg.length,
                self.car_cfg.width,
                nearby,
            ).any()
        )

    # -- integration -----------------------------------------------------
    def step(self, throttle_cmd: float, steer_cmd: float) -> StepResult:
        """Advance the world by one environment step (several physics substeps)."""
        if self.collision:
            return StepResult(collision=True, moved_distance=0.0, substeps=0)

        start_x, start_y = self.state.x, self.state.y
        dt_phys = self.dt / self.substeps
        yaw_rate = 0.0
        collision = False
        used = 0
        for _ in range(self.substeps):
            snapshot = self.state.copy()
            diagnostics = self.car.step(self.state, throttle_cmd, steer_cmd, dt_phys)
            yaw_rate = diagnostics["yaw_rate"]
            used += 1
            if self.collides():
                # Revert the offending substep and stop the car dead.
                self.state = snapshot
                self.state.speed = 0.0
                self.state.throttle = 0.0
                collision = True
                break
            if not (0.0 <= self.state.x <= self.map.width and 0.0 <= self.state.y <= self.map.height):
                self.state = snapshot
                self.state.speed = 0.0
                self.state.throttle = 0.0
                collision = True
                break

        self.collision = collision
        moved = math.hypot(self.state.x - start_x, self.state.y - start_y) if not collision else 0.0
        return StepResult(
            collision=collision,
            moved_distance=moved,
            substeps=used,
            yaw_rate=yaw_rate,
        )

    # -- introspection ---------------------------------------------------
    def snapshot(self) -> Dict[str, float]:
        info = self.state.as_dict()
        info["goal_distance"] = self.distance_to_goal()
        info["collision"] = float(self.collision)
        return info

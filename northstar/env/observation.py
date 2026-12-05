"""Observation vector construction.

Layout (all components normalised to roughly ``[-1, 1]`` and clipped):

======================  ====  ===============================================
Block                   Dim   Meaning
======================  ====  ===============================================
pose                    4     ``x / width``, ``y / height`` (mapped to [-1,1]),
                              ``sin(heading)``, ``cos(heading)``
velocity                3     ``speed / v_max``, longitudinal and lateral body
                              velocity ``/ v_max``
goal                    3     ``distance / map_diagonal``, ``sin`` and ``cos``
                              of the goal bearing relative to the car heading
collision               1     ``1`` on the step the car hits a wall
previous action         4     one-hot of the previously executed action
range sensors           R     ``1 - d / range`` per ray (1 = touching a wall)
======================  ====  ===============================================

The layout is exposed as :attr:`ObservationBuilder.layout` so dashboards, tests
and documentation stay in sync with the actual vector. Blocks can be disabled
through :class:`northstar.config.ObservationConfig`; the network input size and
the checkpoint metadata are derived from the resulting dimension.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from northstar.config import CarConfig, MapConfig, ObservationConfig
from northstar.env.actions import NUM_ACTIONS
from northstar.sim.car import CarState
from northstar.sim.geometry import wrap_angle


class ObservationBuilder:
    """Turns simulator state into the normalised network input."""

    def __init__(
        self,
        cfg: ObservationConfig,
        map_cfg: MapConfig,
        car_cfg: CarConfig,
    ) -> None:
        self.cfg = cfg
        self.map_cfg = map_cfg
        self.car_cfg = car_cfg
        self._layout: List[str] = []
        if cfg.include_pose:
            self._layout += ["x_norm", "y_norm", "heading_sin", "heading_cos"]
        if cfg.include_velocity:
            self._layout += ["speed_norm", "v_long_norm", "v_lat_norm"]
        self._layout += ["goal_distance_norm", "goal_sin", "goal_cos"]
        if cfg.include_collision_flag:
            self._layout += ["collision_flag"]
        if cfg.include_prev_action:
            self._layout += [f"prev_action_{name}" for name in ("forward", "backward", "left", "right")]
        self._layout += [f"ray_{i:02d}" for i in range(int(cfg.num_rays))]
        self._diagonal = math.hypot(map_cfg.width, map_cfg.height)

    # -- metadata --------------------------------------------------------
    @property
    def layout(self) -> List[str]:
        return list(self._layout)

    @property
    def dim(self) -> int:
        return len(self._layout)

    @property
    def num_rays(self) -> int:
        return int(self.cfg.num_rays)

    # -- construction ----------------------------------------------------
    def features(
        self,
        state: CarState,
        goal: tuple,
        sensor_distances: Optional[np.ndarray],
        collision: bool,
        prev_action: int,
        map_width: Optional[float] = None,
        map_height: Optional[float] = None,
    ) -> Dict[str, float]:
        """Named feature values (used by tests, debugging and the dashboard)."""
        width = float(map_width if map_width is not None else self.map_cfg.width)
        height = float(map_height if map_height is not None else self.map_cfg.height)
        max_speed = max(self.car_cfg.max_speed, 1e-6)
        goal_dx = float(goal[0]) - state.x
        goal_dy = float(goal[1]) - state.y
        goal_distance = math.hypot(goal_dx, goal_dy)
        bearing = wrap_angle(math.atan2(goal_dy, goal_dx) - state.heading)

        values: Dict[str, float] = {}
        if self.cfg.include_pose:
            values["x_norm"] = 2.0 * (state.x / width) - 1.0
            values["y_norm"] = 2.0 * (state.y / height) - 1.0
            values["heading_sin"] = math.sin(state.heading)
            values["heading_cos"] = math.cos(state.heading)
        if self.cfg.include_velocity:
            values["speed_norm"] = state.speed / max_speed
            values["v_long_norm"] = state.speed / max_speed
            values["v_lat_norm"] = 0.0
        values["goal_distance_norm"] = goal_distance / max(self._diagonal, 1e-6)
        values["goal_sin"] = math.sin(bearing)
        values["goal_cos"] = math.cos(bearing)
        if self.cfg.include_collision_flag:
            values["collision_flag"] = 1.0 if collision else 0.0
        if self.cfg.include_prev_action:
            for index in range(NUM_ACTIONS):
                values[f"prev_action_{('forward','backward','left','right')[index]}"] = (
                    1.0 if prev_action == index else 0.0
                )
        distances = sensor_distances
        if self.num_rays:
            if distances is None:
                distances = np.full(self.num_rays, self.cfg.sensor_range)
            distances = np.asarray(distances, dtype=np.float64).reshape(-1)
            if distances.size != self.num_rays:
                raise ValueError(
                    f"expected {self.num_rays} sensor distances, got {distances.size}"
                )
            rng = max(self.cfg.sensor_range, 1e-6)
            for i in range(self.num_rays):
                values[f"ray_{i:02d}"] = 1.0 - float(distances[i]) / rng
        return values

    def build(
        self,
        state: CarState,
        goal: tuple,
        sensor_distances: Optional[np.ndarray],
        collision: bool,
        prev_action: int,
        map_width: Optional[float] = None,
        map_height: Optional[float] = None,
    ) -> np.ndarray:
        """Return the ``(dim,)`` ``float32`` observation, clipped to [-1, 1]."""
        values = self.features(
            state,
            goal,
            sensor_distances,
            collision,
            prev_action,
            map_width=map_width,
            map_height=map_height,
        )
        observation = np.fromiter(
            (values[name] for name in self._layout), dtype=np.float32, count=self.dim
        )
        np.clip(observation, -1.0, 1.0, out=observation)
        return observation

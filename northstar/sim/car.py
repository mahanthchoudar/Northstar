"""Kinematic bicycle vehicle model with actuator smoothing.

The model is deliberately independent of any learning code: it consumes two
normalised control commands (``throttle`` in ``[-1, 1]`` and ``steer`` in
``[-1, 1]``) and integrates the state forward. Mapping the four discrete agent
actions onto those commands happens in :mod:`northstar.env.actions`.

Dynamics highlights
-------------------
* Longitudinal acceleration with aerodynamic/rolling drag, limited speed both
  forwards and in reverse.
* Steering angle rate-limited and self-centring, so the wheel returns to
  straight when the agent stops steering.
* Yaw rate is proportional to forward speed (bicycle model). A stationary car
  therefore cannot rotate in place, which removes the classic "spin forever"
  reward exploit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np

from northstar.config import CarConfig
from northstar.sim.geometry import clamp, obb_corners, wrap_angle


@dataclass
class CarState:
    """Full vehicle state (all SI units, angles in radians)."""

    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    speed: float = 0.0
    throttle: float = 0.0
    steer: float = 0.0

    def copy(self) -> "CarState":
        return CarState(
            x=self.x,
            y=self.y,
            heading=self.heading,
            speed=self.speed,
            throttle=self.throttle,
            steer=self.steer,
        )

    def as_dict(self) -> Dict[str, float]:
        return {
            "x": self.x,
            "y": self.y,
            "heading": self.heading,
            "speed": self.speed,
            "throttle": self.throttle,
            "steer": self.steer,
        }


class CarModel:
    """Integrates :class:`CarState` given normalised control commands."""

    def __init__(self, cfg: CarConfig) -> None:
        self.cfg = cfg

    # -- introspection ---------------------------------------------------
    @property
    def half_length(self) -> float:
        return self.cfg.length * 0.5

    @property
    def half_width(self) -> float:
        return self.cfg.width * 0.5

    @property
    def circumradius(self) -> float:
        """Radius of the smallest circle containing the car."""
        return math.hypot(self.half_length, self.half_width)

    def footprint(self, state: CarState) -> np.ndarray:
        return obb_corners(state.x, state.y, state.heading, self.cfg.length, self.cfg.width)

    def velocity(self, state: CarState) -> tuple:
        """World-frame velocity vector ``(vx, vy)``."""
        return (
            state.speed * math.cos(state.heading),
            state.speed * math.sin(state.heading),
        )

    def body_velocity(self, state: CarState) -> tuple:
        """Car-frame velocity ``(longitudinal, lateral)``.

        The kinematic model has no lateral slip, so the lateral component is
        always zero; it is returned explicitly so that the observation vector
        keeps a stable layout when a dynamic model is added later.
        """
        return (state.speed, 0.0)

    def yaw_rate(self, state: CarState) -> float:
        if abs(state.speed) < self.cfg.min_turn_speed:
            return 0.0
        return state.speed / self.cfg.wheelbase * math.tan(state.steer * self.cfg.max_steer)

    # -- integration -----------------------------------------------------
    def step(
        self,
        state: CarState,
        throttle_cmd: float,
        steer_cmd: float,
        dt: float,
    ) -> Dict[str, float]:
        """Advance ``state`` by ``dt`` seconds (mutates and returns diagnostics)."""
        cfg = self.cfg
        throttle_cmd = clamp(float(throttle_cmd), -1.0, 1.0)
        steer_cmd = clamp(float(steer_cmd), -1.0, 1.0)

        # Actuator dynamics: rate-limited approach towards the command.
        delta_throttle = throttle_cmd - state.throttle
        if abs(throttle_cmd) < 1e-9:
            rate = cfg.throttle_release
        elif delta_throttle * state.throttle < 0.0:  # reversing direction
            rate = cfg.throttle_release
        else:
            rate = cfg.throttle_rise
        state.throttle += clamp(delta_throttle, -rate * dt, rate * dt)

        delta_steer = steer_cmd - state.steer
        steer_rate = cfg.steer_rate if abs(steer_cmd) > 1e-9 else cfg.steer_return_rate
        state.steer += clamp(delta_steer, -steer_rate * dt, steer_rate * dt)

        # Longitudinal dynamics.
        if state.throttle > 1e-6:
            accel = state.throttle * cfg.accel
        elif state.throttle < -1e-6:
            # Braking while rolling forward, otherwise reverse thrust.
            accel = state.throttle * (cfg.brake if state.speed > 0.05 else cfg.accel * 0.6)
        else:
            accel = 0.0
        accel -= cfg.drag * state.speed
        state.speed = clamp(state.speed + accel * dt, -cfg.max_reverse_speed, cfg.max_speed)
        if abs(state.throttle) < 1e-6 and abs(state.speed) < 0.05:
            state.speed = 0.0

        # Yaw + position integration (semi-implicit Euler).
        yaw_rate = self.yaw_rate(state)
        state.heading = wrap_angle(state.heading + yaw_rate * dt)
        state.x += state.speed * math.cos(state.heading) * dt
        state.y += state.speed * math.sin(state.heading) * dt
        return {"accel": accel, "yaw_rate": yaw_rate}

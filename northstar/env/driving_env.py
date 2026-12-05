"""Gym-like driving environment used by every learner.

The interface mirrors the common vectorised-RL conventions::

    obs, info = env.reset(seed=None, map_seed=None)
    obs, reward, terminated, truncated, info = env.step(action)

``terminated`` means the episode ended through the task itself (goal reached or
collision); ``truncated`` means the time limit was hit. The distinction matters
for advantage estimation: truncated transitions must be bootstrapped, terminal
ones must not.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from northstar.config import EnvConfig, map_config_for_difficulty
from northstar.env.actions import NUM_ACTIONS, validate_action
from northstar.env.observation import ObservationBuilder
from northstar.env.rewards import RewardFunction
from northstar.sim.mapgen import GameMap, generate_map
from northstar.sim.world import World


class DrivingEnv:
    """Single-car navigation task on a randomly generated map."""

    def __init__(self, cfg: EnvConfig, seed: int = 0) -> None:
        cfg.validate()
        self.cfg = cfg
        self.seed = int(seed) % (2**31 - 1)
        self._rng = np.random.default_rng(self.seed)
        self._episode_index = 0
        self._map: Optional[GameMap] = None
        self.world: Optional[World] = None
        self._done = True
        self._prev_action = -1
        self._steps = 0
        self._episode_return = 0.0
        self._path_length = 0.0
        self._initial_distance = 0.0
        self._components: Dict[str, float] = {}
        self._reward_fn = RewardFunction(cfg.reward)
        self._obs_builder = ObservationBuilder(cfg.observation, cfg.map, cfg.car)
        # Per-episode difficulty sampling (empty list = fixed difficulty).
        self._difficulty_mix = list(cfg.map.difficulty_mix)
        self._mix_configs = {
            name: map_config_for_difficulty(cfg.map, name)
            for name in set(self._difficulty_mix)
        }
        self.last_episode: Optional[Dict[str, Any]] = None

    # -- metadata --------------------------------------------------------
    @property
    def observation_dim(self) -> int:
        return self._obs_builder.dim

    @property
    def num_actions(self) -> int:
        return NUM_ACTIONS

    @property
    def max_steps(self) -> int:
        return int(self.cfg.max_steps)

    @property
    def observation_layout(self):
        return self._obs_builder.layout

    @property
    def episode_index(self) -> int:
        return self._episode_index

    @property
    def game_map(self) -> Optional[GameMap]:
        return self._map

    # -- lifecycle -------------------------------------------------------
    def seed(self, seed: int) -> None:
        self.seed = int(seed) % (2**31 - 1)
        self._rng = np.random.default_rng(self.seed)

    def reset(
        self,
        seed: Optional[int] = None,
        map_seed: Optional[int] = None,
        game_map: Optional[GameMap] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Start a new episode.

        A fresh map is generated from the environment RNG unless ``map_seed``
        (reproducible generation) or ``game_map`` (a specific map, used by
        tests and replays) is provided.
        """
        if seed is not None:
            self.seed(seed)
        if game_map is not None:
            self._map = game_map
        else:
            map_cfg = self.cfg.map
            if self._difficulty_mix:
                name = self._difficulty_mix[int(self._rng.integers(len(self._difficulty_mix)))]
                map_cfg = self._mix_configs[name]
            if map_seed is None:
                map_seed = int(self._rng.integers(0, 2**31 - 1))
            map_seed = int(map_seed) % (2**31 - 1)
            self._map = generate_map(
                map_cfg,
                map_seed,
                car_width=self.cfg.car.width,
                car_length=self.cfg.car.length,
            )
        self.world = World(
            self._map,
            self.cfg.car,
            self.cfg.observation,
            dt=self.cfg.dt,
            substeps=self.cfg.substeps,
        )
        self.world.reset(self._map.start)

        self._episode_index += 1
        self._steps = 0
        self._episode_return = 0.0
        self._path_length = 0.0
        self._prev_action = -1
        self._components = {}
        self._reward_fn.reset()
        self._initial_distance = self.world.distance_to_goal()
        self._done = False

        observation = self._observe()
        info = {
            "map_seed": int(self._map.seed),
            "episode_index": self._episode_index,
            "start_goal_dist": self._initial_distance,
            "num_walls": self._map.num_walls,
            "generator": self._map.generator,
            "difficulty": self._map.difficulty,
            "map_width": self._map.width,
            "map_height": self._map.height,
        }
        return observation, info

    def _observe(self) -> np.ndarray:
        assert self.world is not None and self._map is not None
        return self._obs_builder.build(
            self.world.state,
            self._map.goal,
            self.world.scan(),
            self.world.collision,
            self._prev_action,
            map_width=self._map.width,
            map_height=self._map.height,
        )

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Advance one environment step (``dt`` seconds of simulated time)."""
        if self.world is None or self._map is None:
            raise RuntimeError("call reset() before step()")
        if self._done:
            raise RuntimeError("episode is finished; call reset() before step()")
        action = validate_action(action)

        prev_distance = self.world.distance_to_goal()
        throttle, steer = _action_to_controls(action)
        result = self.world.step(throttle, steer)
        distance = self.world.distance_to_goal()

        collision = bool(result.collision)
        goal_reached = bool(self.world.goal_reached())
        self._steps += 1
        terminated = collision or goal_reached
        truncated = (not terminated) and self._steps >= self.max_steps
        self._path_length += float(result.moved_distance)

        reward, components = self._reward_fn.compute(
            prev_distance=prev_distance,
            distance=distance,
            speed=self.world.state.speed,
            goal_reached=goal_reached,
            collision=collision,
            steps=self._steps,
            max_steps=self.max_steps,
            timeout=bool(truncated),
        )
        self._episode_return += reward
        for key, value in components.items():
            self._components[key] = self._components.get(key, 0.0) + value
        self._prev_action = action
        self._done = terminated or truncated
        observation = self._observe()

        info: Dict[str, Any] = {
            "map_seed": self._map.seed,
            "steps": self._steps,
            "step_reward": reward,
            "reward_components_step": components,
            "distance_to_goal": distance,
            "speed": self.world.state.speed,
            "collision": collision,
            "goal_reached": goal_reached,
            "timeout": bool(truncated),
            "terminal": bool(terminated or truncated),
            "car": (self.world.state.x, self.world.state.y, self.world.state.heading),
        }
        if self._done:
            info["episode"] = self._episode_summary(collision, goal_reached, bool(truncated))
            self.last_episode = info["episode"]
        return observation, float(reward), bool(terminated), bool(truncated), info

    # -- reporting -------------------------------------------------------
    def _episode_summary(
        self, collision: bool, goal_reached: bool, truncated: bool
    ) -> Dict[str, Any]:
        assert self.world is not None and self._map is not None
        success = bool(goal_reached and not collision)
        efficiency = None
        if success and self._path_length > 1e-6:
            # Best possible route: a straight line to the edge of the goal
            # region, so a perfect run scores 1.0.
            optimal_distance = max(0.0, self._initial_distance - self._map.goal_radius)
            efficiency = min(1.0, optimal_distance / self._path_length)
        summary = {
            "reward": float(self._episode_return),
            "steps": int(self._steps),
            "time": float(self._steps * self.cfg.dt),
            "path_length": float(self._path_length),
            "final_distance": float(self.world.distance_to_goal()),
            "start_goal_dist": float(self._initial_distance),
            "success": bool(goal_reached),
            "collision": bool(collision),
            "timeout": bool(truncated),
            "efficiency": float(efficiency) if efficiency is not None else None,
            "map_seed": int(self._map.seed),
            "difficulty": self._map.difficulty,
            "generator": self._map.generator,
            "reward_components": dict(self._components),
            "num_walls": int(self._map.num_walls),
        }
        return summary


def _action_to_controls(action: int) -> Tuple[float, float]:
    """Local copy of the action mapping to keep the hot path allocation free."""
    if action == 0:
        return 1.0, 0.0
    if action == 1:
        return -1.0, 0.0
    if action == 2:
        return 0.0, 1.0
    return 0.0, -1.0

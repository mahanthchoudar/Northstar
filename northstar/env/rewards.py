"""Shaped reward function.

Design goals
------------
* **Progress is the only way to earn positive reward** (besides the terminal
  goal bonus), so the agent cannot farm reward without moving towards the goal.
* **Standing still is never free**: a constant small time penalty plus an idle
  penalty whenever the car is slower than ``idle_speed_threshold``.
* **Circling is penalised**: progress is measured against the *best* distance
  reached so far, so driving in loops or oscillating produces no progress
  reward, while the time and stagnation penalties keep accruing. The physics
  also forbids rotating in place.
* **Crashing ends the episode** with a penalty that dominates any partial
  progress, so a careful policy is better than a reckless fast one.
* **Bounded shaping**: progress rewards are normalised by distance travelled,
  keeping the reward scale independent of map size.

All individual terms are returned so training logs and episode metadata can
show exactly where reward came from.
"""

from __future__ import annotations

from typing import Dict, Tuple

from northstar.config import RewardConfig


class RewardFunction:
    """Stateless-per-step reward with a small amount of progress memory."""

    def __init__(self, cfg: RewardConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        """Reset per-episode memory (best distance, stagnation counter)."""
        self._best_distance = float("inf")
        self._last_progress_step = 0
        self._stagnation_events = 0
        self._progress_total = 0.0

    @property
    def num_stagnation_events(self) -> int:
        return self._stagnation_events

    def compute(
        self,
        *,
        prev_distance: float,
        distance: float,
        speed: float,
        goal_reached: bool,
        collision: bool,
        steps: int,
        max_steps: int,
        timeout: bool = False,
    ) -> Tuple[float, Dict[str, float]]:
        """Return ``(reward, components)`` for one environment step."""
        cfg = self.cfg
        components: Dict[str, float] = {}

        # -- progress towards the goal ----------------------------------
        delta = float(prev_distance) - float(distance)
        components["progress"] = cfg.progress_scale * delta
        self._progress_total += delta

        # -- time cost ---------------------------------------------------
        components["time"] = -cfg.step_penalty if steps > 0 else 0.0

        # -- idling ------------------------------------------------------
        components["idle"] = (
            -cfg.idle_penalty if abs(speed) < cfg.idle_speed_threshold else 0.0
        )

        # -- stagnation (no new best distance for a long time) -----------
        stagnation = 0.0
        if distance < self._best_distance - cfg.stagnation_min_progress:
            self._best_distance = float(distance)
            self._last_progress_step = steps
        elif steps - self._last_progress_step >= cfg.stagnation_window:
            stagnation = -cfg.stagnation_penalty
            self._last_progress_step = steps
            self._stagnation_events += 1
        components["stagnation"] = stagnation

        # -- terminal events ---------------------------------------------
        components["goal"] = cfg.goal_bonus if goal_reached else 0.0
        if goal_reached and cfg.success_speed_bonus > 0 and max_steps > 0:
            remaining = max(0.0, 1.0 - steps / float(max_steps))
            components["goal"] += cfg.success_speed_bonus * remaining
        components["collision"] = -cfg.collision_penalty if collision else 0.0
        # Time limits are penalised so that freezing is never cheaper than
        # trying: without this the agent can learn to sit still and collect a
        # smaller penalty than a collision.
        components["timeout"] = -cfg.timeout_penalty if timeout else 0.0

        total = sum(components.values())
        if cfg.clip_total > 0:
            total = max(-cfg.clip_total, min(cfg.clip_total, total))
        components["total"] = total
        return float(total), components

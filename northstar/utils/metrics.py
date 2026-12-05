"""Running statistics helpers shared by training and evaluation."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Optional, Sequence


@dataclass
class RunningStats:
    """Numerically stable online mean/variance (Welford)."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    @property
    def variance(self) -> float:
        return self.m2 / (self.count - 1) if self.count > 1 else 0.0

    @property
    def std(self) -> float:
        return math.sqrt(self.variance)


class RollingWindow:
    """Fixed-size window with convenience aggregations."""

    def __init__(self, maxlen: int = 200) -> None:
        self.maxlen = maxlen
        self._values: Deque[float] = deque(maxlen=maxlen)

    def add(self, value: float) -> None:
        if value is None or not math.isfinite(value):
            return
        self._values.append(float(value))

    def extend(self, values: Iterable[float]) -> None:
        for value in values:
            self.add(value)

    def __len__(self) -> int:
        return len(self._values)

    @property
    def values(self) -> List[float]:
        return list(self._values)

    def mean(self) -> float:
        return sum(self._values) / len(self._values) if self._values else float("nan")

    def last(self) -> float:
        return self._values[-1] if self._values else float("nan")

    def max(self) -> float:
        return max(self._values) if self._values else float("nan")

    def min(self) -> float:
        return min(self._values) if self._values else float("nan")


EPISODE_FIELDS = (
    "reward",
    "steps",
    "time",
    "path_length",
    "final_distance",
    "start_goal_dist",
    "efficiency",
)


def summarize_episodes(episodes: Sequence[Dict[str, object]]) -> Dict[str, float]:
    """Aggregate a list of episode summaries into the metrics used in reports."""
    count = len(episodes)
    if count == 0:
        return {
            "episodes": 0,
            "success_rate": float("nan"),
            "collision_rate": float("nan"),
            "timeout_rate": float("nan"),
            "mean_reward": float("nan"),
            "mean_steps": float("nan"),
            "mean_time": float("nan"),
            "mean_path_length": float("nan"),
            "mean_final_distance": float("nan"),
            "mean_efficiency": float("nan"),
        }

    def rate(key: str) -> float:
        return sum(1.0 for ep in episodes if ep.get(key)) / count

    def mean(key: str, only_success: bool = False) -> float:
        values = [
            float(ep[key])
            for ep in episodes
            if (ep.get(key) is not None and (not only_success or ep.get("success")))
        ]
        return sum(values) / len(values) if values else float("nan")

    return {
        "episodes": count,
        "success_rate": rate("success"),
        "collision_rate": rate("collision"),
        "timeout_rate": rate("timeout"),
        "mean_reward": mean("reward"),
        "mean_steps": mean("steps"),
        "mean_time": mean("time"),
        "mean_path_length": mean("path_length"),
        "mean_final_distance": mean("final_distance"),
        "mean_efficiency": mean("efficiency", only_success=True),
    }

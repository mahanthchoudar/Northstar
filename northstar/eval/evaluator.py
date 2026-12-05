"""Evaluation pipeline on unseen maps and a difficulty ladder.

Evaluation maps are drawn from a seed stream that is disjoint from the training
stream (``derive_seed(seed, "eval-map", difficulty, index)`` vs
``derive_seed(seed, "train", env_index)``), so a model is never scored on maps
it was trained on.
"""

from __future__ import annotations

import csv
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from northstar.config import EnvConfig, map_config_for_difficulty
from northstar.env.driving_env import DrivingEnv
from northstar.utils.logging_utils import get_logger, write_json
from northstar.utils.metrics import summarize_episodes
from northstar.utils.seeding import derive_seed


class Evaluator:
    """Runs a policy over freshly generated maps."""

    def __init__(
        self,
        env_cfg: EnvConfig,
        seed: int = 0,
        deterministic: bool = True,
        difficulties: Optional[Sequence[str]] = None,
    ) -> None:
        self.env_cfg = env_cfg
        self.seed = int(seed)
        self.deterministic = bool(deterministic)
        self.difficulties = list(difficulties or ["easy", "medium"])
        self.logger = get_logger("eval")

    def env_for(self, difficulty: str, episode_index: int, episodes: int) -> DrivingEnv:
        map_cfg = map_config_for_difficulty(self.env_cfg.map, difficulty)
        cfg = replace(self.env_cfg, map=map_cfg)
        seed = derive_seed(self.seed, "eval-env", difficulty, episode_index)
        return DrivingEnv(cfg, seed=seed)

    def evaluate(
        self,
        policy,
        episodes: int = 10,
        difficulties: Optional[Sequence[str]] = None,
        include_episodes: bool = True,
        model_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate ``policy`` on ``episodes`` maps per difficulty level."""
        difficulties = list(difficulties or self.difficulties)
        if not difficulties:
            raise ValueError("at least one difficulty is required")
        started = time.time()
        by_difficulty: Dict[str, Dict[str, Any]] = {}
        per_episode: List[Dict[str, Any]] = []

        for difficulty in difficulties:
            episode_summaries: List[Dict[str, Any]] = []
            for index in range(int(episodes)):
                env = self.env_for(difficulty, index, episodes)
                map_seed = derive_seed(self.seed, "eval-map", difficulty, index)
                obs, info = env.reset(map_seed=map_seed)
                done = False
                last_info: Dict[str, Any] = info
                try:
                    while not done:
                        action = int(
                            policy.act(
                                np.asarray(obs, dtype=np.float32)[None, :],
                                deterministic=self.deterministic,
                            )["actions"][0]
                        )
                        obs, _reward, terminated, truncated, last_info = env.step(action)
                        done = bool(terminated or truncated)
                except Exception as exc:  # keep evaluating the remaining episodes
                    self.logger.error(
                        "evaluation episode failed (%s/%d): %s", difficulty, index, exc
                    )
                    continue
                summary = dict(last_info.get("episode", {}))
                summary["difficulty"] = difficulty
                summary["map_seed"] = int(map_seed)
                episode_summaries.append(summary)
                per_episode.append(summary)
            stats = summarize_episodes(episode_summaries)
            stats["difficulty"] = difficulty
            stats["episodes"] = len(episode_summaries)
            by_difficulty[difficulty] = stats

        aggregate = summarize_episodes(per_episode)
        aggregate["difficulties"] = difficulties
        aggregate["episodes_per_difficulty"] = int(episodes)
        result: Dict[str, Any] = {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": model_path,
            "seed": self.seed,
            "deterministic": self.deterministic,
            "elapsed_seconds": round(time.time() - started, 3),
            "aggregate": aggregate,
            "by_difficulty": by_difficulty,
        }
        if include_episodes:
            result["episodes"] = per_episode
        return result


def write_evaluation(result: Dict[str, Any], json_path: "str | Path", csv_path: Optional["str | Path"] = None) -> None:
    """Persist an evaluation result as JSON and (optionally) CSV."""
    write_json(json_path, result)
    if csv_path is None:
        return
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for difficulty, stats in result.get("by_difficulty", {}).items():
        rows.append(
            {
                "difficulty": difficulty,
                "episodes": stats.get("episodes"),
                "success_rate": _round(stats.get("success_rate")),
                "collision_rate": _round(stats.get("collision_rate")),
                "timeout_rate": _round(stats.get("timeout_rate")),
                "mean_completion_time": _round(stats.get("mean_time")),
                "mean_steps": _round(stats.get("mean_steps")),
                "mean_path_length": _round(stats.get("mean_path_length")),
                "mean_path_efficiency": _round(stats.get("mean_efficiency")),
                "mean_final_distance": _round(stats.get("mean_final_distance")),
            }
        )
    if not rows:
        return
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _round(value: Any, digits: int = 4) -> Any:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    if number != number:  # NaN
        return ""
    return round(number, digits)

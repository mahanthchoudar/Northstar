"""Rollout storage and advantage estimation.

Handles the distinction between *terminated* (goal/collision) and *truncated*
(time limit) episodes:

* terminated transitions are not bootstrapped,
* truncated transitions are bootstrapped from the value of the final
  observation returned by the environment,
* the generalised advantage recursion is cut at every episode boundary.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch


class RolloutBuffer:
    """Fixed-length on-policy rollout for a vectorised environment."""

    def __init__(self, length: int, num_envs: int, obs_dim: int) -> None:
        if length < 1 or num_envs < 1:
            raise ValueError("rollout length and num_envs must be positive")
        self.length = int(length)
        self.num_envs = int(num_envs)
        self.obs_dim = int(obs_dim)
        self.observations = np.zeros((length, num_envs, obs_dim), dtype=np.float32)
        self.actions = np.zeros((length, num_envs), dtype=np.int64)
        self.log_probs = np.zeros((length, num_envs), dtype=np.float32)
        self.values = np.zeros((length, num_envs), dtype=np.float32)
        self.rewards = np.zeros((length, num_envs), dtype=np.float32)
        self.terminated = np.zeros((length, num_envs), dtype=bool)
        self.truncated = np.zeros((length, num_envs), dtype=bool)
        self.advantages = np.zeros((length, num_envs), dtype=np.float32)
        self.returns = np.zeros((length, num_envs), dtype=np.float32)
        self._filled = 0

    # -- collection ------------------------------------------------------
    def add(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
        rewards: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
    ) -> None:
        index = self._filled
        if index >= self.length:
            raise RuntimeError("rollout buffer is full")
        self.observations[index] = obs
        self.actions[index] = actions
        self.log_probs[index] = log_probs
        self.values[index] = values
        self.rewards[index] = rewards
        self.terminated[index] = terminated
        self.truncated[index] = truncated
        self._filled += 1

    @property
    def is_full(self) -> bool:
        return self._filled >= self.length

    @property
    def filled(self) -> int:
        return self._filled

    def reset(self) -> None:
        self._filled = 0

    # -- advantage estimation --------------------------------------------
    def compute_gae(
        self,
        gamma: float,
        gae_lambda: float,
        last_values: np.ndarray,
        truncated_values: Optional[np.ndarray] = None,
    ) -> None:
        """Fill ``advantages`` and ``returns``.

        ``truncated_values`` holds ``V(final_observation)`` for every truncated
        step (zero elsewhere); it is required for correct bootstrapping.
        """
        length = self.length
        next_values = np.zeros_like(self.values)
        if length > 1:
            next_values[:-1] = self.values[1:]
        next_values[-1] = np.asarray(last_values, dtype=np.float64)
        if truncated_values is not None:
            next_values = np.where(self.truncated, truncated_values, next_values)
        else:  # pragma: no cover - defensive
            next_values = np.where(self.truncated, self.values, next_values)

        terminated = self.terminated.astype(np.float64)
        episode_end = (self.terminated | self.truncated).astype(np.float64)
        last_advantage = np.zeros(self.num_envs, dtype=np.float64)
        advantages = np.zeros_like(self.values, dtype=np.float64)
        for step in reversed(range(length)):
            bootstrap = 1.0 - terminated[step]
            delta = (
                self.rewards[step].astype(np.float64)
                + gamma * next_values[step] * bootstrap
                - self.values[step]
            )
            last_advantage = delta + gamma * gae_lambda * (1.0 - episode_end[step]) * last_advantage
            advantages[step] = last_advantage
        self.advantages = advantages.astype(np.float32)
        self.returns = (advantages + self.values).astype(np.float32)

    # -- tensor conversion -----------------------------------------------
    def tensors(
        self,
        device: torch.device,
        normalize_advantages: bool = True,
        minibatches: int = 1,
    ) -> Dict[str, torch.Tensor]:
        """Flatten the rollout into tensors suitable for PPO updates."""
        obs = torch.as_tensor(self.observations.reshape(-1, self.obs_dim), device=device)
        actions = torch.as_tensor(self.actions.reshape(-1), device=device)
        old_log_probs = torch.as_tensor(self.log_probs.reshape(-1), device=device)
        advantages = torch.as_tensor(self.advantages.reshape(-1), device=device)
        returns = torch.as_tensor(self.returns.reshape(-1), device=device)
        values = torch.as_tensor(self.values.reshape(-1), device=device)
        if normalize_advantages:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return {
            "obs": obs,
            "actions": actions,
            "old_log_probs": old_log_probs,
            "advantages": advantages,
            "returns": returns,
            "values": values,
            "size": torch.as_tensor(self.observations.shape[0] * self.num_envs),
        }

    # -- reporting -------------------------------------------------------
    def statistics(self) -> Dict[str, float]:
        """Diagnostics used by the trainer and dashboard."""
        values = self.values.reshape(-1).astype(np.float64)
        returns = self.returns.reshape(-1).astype(np.float64)
        var_returns = float(np.var(returns)) if returns.size else 0.0
        explained = (
            1.0 - float(np.var(returns - values)) / var_returns if var_returns > 1e-8 else float("nan")
        )
        return {
            "reward_mean": float(self.rewards.mean()),
            "reward_sum": float(self.rewards.sum()),
            "value_mean": float(values.mean()),
            "advantage_mean": float(self.advantages.mean()),
            "advantage_std": float(self.advantages.std()),
            "explained_variance": explained,
            "terminated_fraction": float(self.terminated.mean()),
            "truncated_fraction": float(self.truncated.mean()),
        }

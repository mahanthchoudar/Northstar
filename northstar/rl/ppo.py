"""Proximal Policy Optimisation learner."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from northstar.config import PPOConfig
from northstar.rl.policy import ActorCritic
from northstar.rl.rollout import RolloutBuffer


class PPO:
    """PPO with clipped surrogate objective, GAE and entropy regularisation."""

    def __init__(
        self,
        cfg: PPOConfig,
        obs_dim: int,
        num_actions: int,
        device: str = "cpu",
    ) -> None:
        cfg.validate()
        self.cfg = cfg
        self.device = torch.device(device)
        self.model = ActorCritic(
            obs_dim, num_actions, cfg.hidden_sizes, cfg.activation
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=cfg.learning_rate, eps=1e-5
        )
        self.update_count = 0

    # -- inference -------------------------------------------------------
    @torch.no_grad()
    def act(
        self, observations: np.ndarray, deterministic: bool = False
    ) -> Dict[str, np.ndarray]:
        """Batched action selection for a ``(N, obs_dim)`` array."""
        obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        self.model.eval()
        actions, log_probs, values, entropy = self.model.act(obs, deterministic=deterministic)
        self.model.train()
        return {
            "actions": actions.cpu().numpy().astype(np.int64),
            "log_probs": log_probs.cpu().numpy().astype(np.float32),
            "values": values.cpu().numpy().astype(np.float32),
            "entropy": float(entropy.mean().item()),
        }

    @torch.no_grad()
    def value(self, observations: np.ndarray) -> np.ndarray:
        obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        self.model.eval()
        values = self.model.value(obs)
        self.model.train()
        return values.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def action_probabilities(self, observations: np.ndarray) -> np.ndarray:
        obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        logits, _ = self.model(obs)
        return torch.softmax(logits, dim=-1).cpu().numpy()

    # -- learning --------------------------------------------------------
    def update(self, rollout: RolloutBuffer, lr_scale: float = 1.0) -> Dict[str, float]:
        """Run ``epochs`` passes of clipped PPO over a filled rollout."""
        cfg = self.cfg
        for group in self.optimizer.param_groups:
            group["lr"] = cfg.learning_rate * float(lr_scale)
        batch = rollout.tensors(
            self.device, normalize_advantages=cfg.normalize_adv
        )
        n_samples = int(batch["size"].item())
        if n_samples == 0:
            return {}

        policy_losses = []
        value_losses = []
        entropies = []
        approx_kls = []
        clip_fractions = []
        grad_norms = []
        epochs_run = 0

        for _epoch in range(cfg.epochs):
            permutation = torch.randperm(n_samples)
            epoch_kls = []
            for start in range(0, n_samples, cfg.minibatch_size):
                indices = permutation[start : start + cfg.minibatch_size].to(self.device)
                log_probs, entropy, values = self.model.evaluate_actions(
                    batch["obs"][indices], batch["actions"][indices]
                )
                log_ratio = log_probs - batch["old_log_probs"][indices]
                ratio = log_ratio.exp()
                advantages = batch["advantages"][indices]

                surrogate_1 = ratio * advantages
                surrogate_2 = (
                    torch.clamp(ratio, 1.0 - cfg.clip_ratio, 1.0 + cfg.clip_ratio) * advantages
                )
                policy_loss = -torch.min(surrogate_1, surrogate_2).mean()
                value_loss = 0.5 * ((values - batch["returns"][indices]) ** 2).mean()
                entropy_mean = entropy.mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy_mean

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                total_norm = nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                grad_norms.append(float(total_norm))
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_fraction = (
                        ((ratio - 1.0).abs() > cfg.clip_ratio).float().mean().item()
                    )
                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy_mean.item()))
                approx_kls.append(approx_kl)
                clip_fractions.append(clip_fraction)
                epoch_kls.append(approx_kl)
            epochs_run += 1
            # KL-based early stopping keeps updates inside the trust region.
            if cfg.target_kl > 0 and epoch_kls and float(np.mean(epoch_kls)) > 1.5 * cfg.target_kl:
                break

        self.update_count += 1
        return {
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else float("nan"),
            "value_loss": float(np.mean(value_losses)) if value_losses else float("nan"),
            "entropy": float(np.mean(entropies)) if entropies else float("nan"),
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else float("nan"),
            "clip_fraction": float(np.mean(clip_fractions)) if clip_fractions else float("nan"),
            "grad_norm": float(np.mean(grad_norms)) if grad_norms else float("nan"),
            "epochs_run": float(epochs_run),
            "learning_rate": float(cfg.learning_rate * lr_scale),
            "samples": float(n_samples),
        }

    # -- persistence -----------------------------------------------------
    def state_dict(self) -> Dict[str, object]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "update_count": self.update_count,
            "ppo_config": self.cfg.to_dict() if hasattr(self.cfg, "to_dict") else None,
        }

    def load_state_dict(self, state: Dict[str, object], load_optimizer: bool = True) -> None:
        self.model.load_state_dict(state["model"])
        if load_optimizer and state.get("optimizer") is not None:
            try:
                self.optimizer.load_state_dict(_to_device(state["optimizer"], self.device))
            except (ValueError, KeyError):  # parameter groups changed; keep fresh optimiser
                pass
        self.update_count = int(state.get("update_count", 0))

    def train(self) -> None:
        self.model.train()

    def eval(self) -> None:
        self.model.eval()


def _to_device(value: object, device: torch.device) -> object:
    """Recursively move tensors inside an (optimiser) state dict to ``device``."""
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    return value

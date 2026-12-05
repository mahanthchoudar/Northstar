"""Actor-critic neural network.

A shared-trunk MLP with two heads:

* **policy head** producing logits over the four discrete actions,
* **value head** producing a scalar state-value estimate.

Hidden layer sizes, activation and initialisation are configurable; the default
``[128, 128]`` with ``tanh`` is small enough to train on a laptop CPU and
expressive enough for the observation vector used here.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn


def _activation(name: str) -> nn.Module:
    name = (name or "tanh").lower()
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "elu":
        return nn.ELU()
    raise ValueError(f"unknown activation {name!r}")


class ActorCritic(nn.Module):
    """Shared-trunk actor-critic for a discrete action space."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden_sizes: Sequence[int] = (128, 128),
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        if obs_dim <= 0:
            raise ValueError("obs_dim must be positive")
        if num_actions <= 0:
            raise ValueError("num_actions must be positive")
        self.obs_dim = int(obs_dim)
        self.num_actions = int(num_actions)
        self.hidden_sizes: List[int] = [int(h) for h in hidden_sizes]
        self.activation = activation

        layers: List[nn.Module] = []
        last = self.obs_dim
        for size in self.hidden_sizes:
            layers += [nn.Linear(last, size), _activation(activation)]
            last = size
        self.trunk = nn.Sequential(*layers) if layers else nn.Identity()
        self.policy_head = nn.Linear(last, self.num_actions)
        self.value_head = nn.Linear(last, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        nonlinear = self.activation.lower() in ("tanh", "elu")
        gain = math.sqrt(2.0) if nonlinear else math.sqrt(2.0)
        for module in self.trunk:
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=gain)
                nn.init.zeros_(module.bias)
        # Small policy head keeps the initial policy close to uniform.
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    # -- forward ---------------------------------------------------------
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.trunk(obs)
        logits = self.policy_head(features)
        value = self.value_head(features).squeeze(-1)
        return logits, value

    def act(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or argmax) actions. Returns actions, log-probs, values, entropy."""
        logits, value = self.forward(obs)
        dist = torch.distributions.Categorical(logits=logits)
        if deterministic:
            actions = torch.argmax(logits, dim=-1)
        else:
            actions = dist.sample()
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return actions, log_prob, value, entropy

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Log-probs, entropy and values for PPO updates."""
        logits, value = self.forward(obs)
        dist = torch.distributions.Categorical(logits=logits)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy, value

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        _, value = self.forward(obs)
        return value

    # -- metadata --------------------------------------------------------
    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def describe(self) -> dict:
        return {
            "obs_dim": self.obs_dim,
            "num_actions": self.num_actions,
            "hidden_sizes": list(self.hidden_sizes),
            "activation": self.activation,
            "parameters": self.num_parameters,
        }

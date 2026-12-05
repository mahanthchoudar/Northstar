"""Deterministic seeding helpers.

Every stochastic component in the platform draws from a *derived* seed instead
of the global RNG. That makes it possible to reproduce a single environment (or
a single evaluation map) without replaying the whole training run, and it
guarantees that training maps never leak into evaluation maps.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

import numpy as np

_MAX_SEED = 2**31 - 1


def derive_seed(base: int, *parts: Any) -> int:
    """Deterministically mix ``base`` and ``parts`` into a 31-bit seed."""
    digest = hashlib.blake2b(digest_size=8)
    digest.update(str(int(base)).encode("utf-8"))
    for part in parts:
        digest.update(b"|")
        digest.update(str(part).encode("utf-8"))
    return int.from_bytes(digest.digest(), "little") % _MAX_SEED


def episode_seed(base: int, stream: str, index: int) -> int:
    """Seed for one episode of one named stream (``train`` or ``eval``)."""
    return derive_seed(base, stream, index)


def seed_everything(seed: int) -> None:
    """Seed python, numpy and (if installed) torch global RNGs."""
    seed = int(seed) % _MAX_SEED
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is optional for the simulator-only layers
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover - torch always present in practice
        pass


def rng_state() -> dict:
    """Snapshot global RNG state so a run can be resumed bit-exactly."""
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    try:
        import torch

        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
    except Exception:  # pragma: no cover
        pass
    return state


def restore_rng_state(state: dict) -> None:
    """Restore a snapshot produced by :func:`rng_state`."""
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        try:
            import torch

            torch.set_rng_state(state["torch"])
        except Exception:  # pragma: no cover
            pass
    if "cuda" in state:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.set_rng_state_all(state["cuda"])
        except Exception:  # pragma: no cover
            pass


def make_rng(seed: int) -> np.random.Generator:
    """Return a numpy Generator for ``seed``."""
    return np.random.default_rng(int(seed) % _MAX_SEED)

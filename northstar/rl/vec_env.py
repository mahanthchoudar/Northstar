"""Vectorised environments: in-process and genuinely parallel backends.

Both backends expose the same API and are *state independent*: every worker
owns its own ``DrivingEnv``, its own map generator RNG and its own vehicle
state, so no mutable simulation state is shared between environments.

``serial``
    Environments stepped in a loop inside the training process. Lowest
    overhead, best choice for small environment counts on a laptop.
``subprocess``
    One OS process per environment (``spawn`` context, no torch in workers).
    This is where real wall-clock parallelism comes from, because the
    simulator is pure-Python/numpy and therefore GIL bound.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from northstar.config import EnvConfig, TrainConfig
from northstar.env.driving_env import DrivingEnv
from northstar.utils.seeding import derive_seed

StepReturn = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]


class VecEnv:
    """Interface shared by every vectorised backend."""

    num_envs: int
    observation_dim: int
    num_actions: int

    def reset(self) -> Tuple[np.ndarray, List[Dict[str, Any]]]:  # pragma: no cover
        raise NotImplementedError

    def step(self, actions: Sequence[int]) -> StepReturn:  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self) -> "VecEnv":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


class SerialVecEnv(VecEnv):
    """All environments in the current process."""

    def __init__(
        self,
        env_cfg: EnvConfig,
        num_envs: int = 8,
        base_seed: int = 0,
        seed_stream: str = "train",
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        self.env_config = env_cfg
        self.num_envs = int(num_envs)
        self.seed_stream = seed_stream
        self.envs = [
            DrivingEnv(env_cfg, seed=derive_seed(base_seed, seed_stream, index))
            for index in range(self.num_envs)
        ]
        self.observation_dim = self.envs[0].observation_dim
        self.num_actions = self.envs[0].num_actions

    def reset(self) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        observations = []
        infos = []
        for env in self.envs:
            obs, info = env.reset()
            observations.append(obs)
            infos.append(info)
        return np.stack(observations), infos

    def step(self, actions: Sequence[int]) -> StepReturn:
        if len(actions) != self.num_envs:
            raise ValueError(f"expected {self.num_envs} actions, got {len(actions)}")
        observations = np.empty((self.num_envs, self.observation_dim), dtype=np.float32)
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terminated = np.zeros(self.num_envs, dtype=bool)
        truncated = np.zeros(self.num_envs, dtype=bool)
        infos: List[Dict[str, Any]] = []
        for index, env in enumerate(self.envs):
            obs, reward, term, trunc, info = env.step(int(actions[index]))
            if term or trunc:
                # Keep the true final observation for correct bootstrapping.
                info["terminal_observation"] = obs
                obs, reset_info = env.reset()
                info["reset_info"] = reset_info
            observations[index] = obs
            rewards[index] = reward
            terminated[index] = term
            truncated[index] = trunc
            info["env_index"] = index
            infos.append(info)
        return observations, rewards, terminated, truncated, infos

    def close(self) -> None:
        for env in self.envs:
            env.world = None


def _worker_loop(connection, env_cfg_dict: Dict[str, Any], seed: int, index: int) -> None:
    """Child process: own one environment and answer step/reset commands."""
    try:
        env = DrivingEnv(EnvConfig.from_dict(env_cfg_dict), seed=seed)
        obs, info = env.reset()
        connection.send(("ready", obs, info))
        while True:
            message = connection.recv()
            command = message[0]
            if command == "step":
                obs, reward, terminated, truncated, info = env.step(int(message[1]))
                if terminated or truncated:
                    info["terminal_observation"] = obs
                    obs, reset_info = env.reset()
                    info["reset_info"] = reset_info
                connection.send(("step", obs, reward, terminated, truncated, info))
            elif command == "reset":
                if len(message) > 1 and message[1] is not None:
                    env.seed(int(message[1]))
                obs, info = env.reset()
                connection.send(("reset", obs, info))
            elif command == "close":
                break
            else:  # pragma: no cover - defensive
                connection.send(("error", f"unknown command {command!r}"))
    except (EOFError, KeyboardInterrupt):  # parent went away
        pass
    except Exception as exc:  # pragma: no cover - surfaced to the parent below
        try:
            connection.send(("error", f"{type(exc).__name__}: {exc}"))
        except Exception:
            pass
    finally:
        try:
            connection.close()
        except Exception:
            pass


class SubprocVecEnv(VecEnv):
    """One OS process per environment, communicated over pipes."""

    def __init__(
        self,
        env_cfg: EnvConfig,
        num_envs: int = 8,
        base_seed: int = 0,
        seed_stream: str = "train",
        timeout: float = 120.0,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        self.env_config = env_cfg
        self.num_envs = int(num_envs)
        self.seed_stream = seed_stream
        self.timeout = float(timeout)
        self._context = mp.get_context("spawn")
        self._connections: List[Any] = []
        self._processes: List[Any] = []
        cfg_dict = asdict(env_cfg)
        try:
            for index in range(self.num_envs):
                parent, child = self._context.Pipe(duplex=True)
                process = self._context.Process(
                    target=_worker_loop,
                    args=(child, cfg_dict, derive_seed(base_seed, seed_stream, index), index),
                    daemon=True,
                )
                process.start()
                child.close()
                self._connections.append(parent)
                self._processes.append(process)
            ready = [self._receive(conn) for conn in self._connections]
        except Exception:
            self.close()
            raise
        first = ready[0]
        if first[0] != "ready":
            self.close()
            raise RuntimeError(f"worker failed to start: {first!r}")
        self.observation_dim = int(first[1].shape[0])
        self.num_actions = 4
        self._pending: List[Tuple[np.ndarray, Dict[str, Any]]] = [
            (item[1], item[2]) for item in ready
        ]

    # -- internals -------------------------------------------------------
    def _receive(self, connection) -> Tuple[Any, ...]:
        if not connection.poll(self.timeout):
            raise RuntimeError(
                f"vectorised environment timed out after {self.timeout:.0f}s"
            )
        message = connection.recv()
        if message[0] == "error":
            raise RuntimeError(f"environment worker error: {message[1]}")
        return message

    def _broadcast(self, command: str, payload: Optional[Any] = None) -> List[Tuple[Any, ...]]:
        for connection in self._connections:
            connection.send((command, payload))
        return [self._receive(connection) for connection in self._connections]

    # -- VecEnv API ------------------------------------------------------
    def reset(self) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        if self._pending:
            observations = np.stack([item[0] for item in self._pending])
            infos = [item[1] for item in self._pending]
            self._pending = []
            for index, info in enumerate(infos):
                info["env_index"] = index
            return observations, infos
        messages = self._broadcast("reset", None)
        for message in messages:
            if message[0] != "reset":
                raise RuntimeError(f"unexpected worker reply {message[0]!r}")
        infos = [m[2] for m in messages]
        for index, info in enumerate(infos):
            info["env_index"] = index
        return np.stack([m[1] for m in messages]), infos

    def step(self, actions: Sequence[int]) -> StepReturn:
        if len(actions) != self.num_envs:
            raise ValueError(f"expected {self.num_envs} actions, got {len(actions)}")
        for connection, action in zip(self._connections, actions):
            connection.send(("step", int(action)))
        messages = [self._receive(connection) for connection in self._connections]
        observations = np.stack([m[1] for m in messages]).astype(np.float32)
        rewards = np.asarray([m[2] for m in messages], dtype=np.float32)
        terminated = np.asarray([m[3] for m in messages], dtype=bool)
        truncated = np.asarray([m[4] for m in messages], dtype=bool)
        infos = [m[5] for m in messages]
        for index, info in enumerate(infos):
            info["env_index"] = index
        return observations, rewards, terminated, truncated, infos

    def close(self) -> None:
        for connection in self._connections:
            try:
                connection.send(("close", None))
            except Exception:
                pass
        for process in self._processes:
            process.join(timeout=5.0)
            if process.is_alive():  # pragma: no cover - defensive
                process.terminate()
                process.join(timeout=2.0)
        for connection in self._connections:
            try:
                connection.close()
            except Exception:
                pass
        self._connections = []
        self._processes = []


def make_vec_env(cfg: TrainConfig, base_seed: Optional[int] = None, seed_stream: str = "train") -> VecEnv:
    """Build the vectorised environment described by a training config."""
    base = cfg.seed if base_seed is None else int(base_seed)
    if cfg.vec_backend == "subprocess":
        return SubprocVecEnv(cfg.env, cfg.num_envs, base_seed=base, seed_stream=seed_stream)
    return SerialVecEnv(cfg.env, cfg.num_envs, base_seed=base, seed_stream=seed_stream)

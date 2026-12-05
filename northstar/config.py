"""Typed configuration for every layer of the platform.

All hyper-parameters live in dataclasses so that:

* defaults are documented in one place,
* YAML files are validated (unknown keys are rejected instead of silently
  ignored, which is a common source of "why is my experiment wrong" bugs),
* configurations can be snapshotted next to a checkpoint and re-loaded later.

The module deliberately has no imports from :mod:`northstar.env`,
:mod:`northstar.rl` or :mod:`northstar.sim` to keep the dependency graph
acyclic: everything imports the config, the config imports nothing.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

CONFIG_FORMAT_VERSION = 1

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

GENERATORS = ("scatter", "maze", "mixed")
HEADING_MODES = ("random", "goal")
VEC_BACKENDS = ("serial", "subprocess")
DEVICES = ("auto", "cpu", "mps", "cuda")
ACTIVATIONS = ("tanh", "relu", "elu")
LR_SCHEDULES = ("constant", "linear")

#: Named map presets. A preset only *fills in* keys the user did not specify,
#: so explicit YAML values always win. Difficulty is monotone: each step up the
#: ladder adds walls and lengthens the required route.
MAP_PRESETS: Dict[str, Dict[str, Any]] = {
    "easy": {
        "generator": "scatter",
        "num_obstacles": 6,
        "obstacle_size": (3.0, 7.0),
        "start_goal_min_dist": 16.0,
        "goal_radius": 2.6,
    },
    "medium": {
        "generator": "scatter",
        "num_obstacles": 14,
        "obstacle_size": (3.0, 10.0),
        "start_goal_min_dist": 24.0,
        "goal_radius": 2.4,
    },
    "hard": {
        "generator": "mixed",
        "num_obstacles": 10,
        "obstacle_size": (3.0, 9.0),
        "maze_cells": 7,
        "open_ratio": 0.25,
        "start_goal_min_dist": 28.0,
        "goal_radius": 2.2,
    },
    "extreme": {
        "generator": "maze",
        "maze_cells": 10,
        "open_ratio": 0.05,
        "start_goal_min_dist": 32.0,
        "goal_radius": 2.2,
    },
}


class ConfigError(ValueError):
    """Raised when a configuration file or override is invalid."""


# ---------------------------------------------------------------------------
# Environment-side configuration
# ---------------------------------------------------------------------------


class ConfigMixin:
    """Shared ``dict`` (de)serialisation with strict key validation."""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> Any:
        return _build(cls, data or {}, cls.__name__)

    def copy(self) -> Any:
        return _build(type(self), asdict(self), type(self).__name__)


@dataclass
class MapConfig(ConfigMixin):
    """Random map generation parameters."""

    generator: str = "scatter"
    difficulty: str = "custom"
    #: Per-episode difficulty presets. Empty means "use ``difficulty`` for every
    #: episode". A non-empty list makes each reset sample one entry (repeats act
    #: as weights), so a single policy trains on the whole map distribution.
    difficulty_mix: List[str] = field(default_factory=list)
    width: float = 64.0
    height: float = 64.0
    wall_thickness: float = 0.8
    border_thickness: float = 0.8
    num_obstacles: int = 12
    obstacle_size: Tuple[float, float] = (3.0, 10.0)
    obstacle_margin: float = 2.5
    maze_cells: int = 8
    open_ratio: float = 0.2
    goal_radius: float = 2.4
    start_goal_min_dist: float = 24.0
    start_clearance: float = 3.0
    heading_mode: str = "random"
    boundary: bool = True

    def validate(self) -> None:
        if self.generator not in GENERATORS:
            raise ConfigError(
                f"env.map.generator must be one of {GENERATORS}, got {self.generator!r}"
            )
        if self.heading_mode not in HEADING_MODES:
            raise ConfigError(
                f"env.map.heading_mode must be one of {HEADING_MODES}, "
                f"got {self.heading_mode!r}"
            )
        if self.difficulty != "custom" and self.difficulty not in MAP_PRESETS:
            raise ConfigError(
                f"env.map.difficulty must be 'custom' or one of "
                f"{sorted(MAP_PRESETS)}, got {self.difficulty!r}"
            )
        for name in self.difficulty_mix:
            if name not in MAP_PRESETS:
                raise ConfigError(
                    f"env.map.difficulty_mix entries must be one of "
                    f"{sorted(MAP_PRESETS)}, got {name!r}"
                )
        if self.width < 20 or self.height < 20:
            raise ConfigError("env.map.width/height must be >= 20 metres")
        if self.width > 400 or self.height > 400:
            raise ConfigError("env.map.width/height must be <= 400 metres")
        if not 0.1 <= self.wall_thickness <= 6.0:
            raise ConfigError("env.map.wall_thickness must be in [0.1, 6.0]")
        lo, hi = self.obstacle_size
        if not (lo > 0 and hi >= lo):
            raise ConfigError("env.map.obstacle_size must be (min, max) with 0 < min <= max")
        if hi > min(self.width, self.height) / 2.0:
            raise ConfigError("env.map.obstacle_size max is too large for the map")
        if self.obstacle_margin < 0:
            raise ConfigError("env.map.obstacle_margin must be >= 0")
        if self.num_obstacles < 0:
            raise ConfigError("env.map.num_obstacles must be >= 0")
        if not 3 <= self.maze_cells <= 30:
            raise ConfigError("env.map.maze_cells must be in [3, 30]")
        if not 0.0 <= self.open_ratio <= 0.9:
            raise ConfigError("env.map.open_ratio must be in [0, 0.9]")
        if not 0.5 <= self.goal_radius <= 20.0:
            raise ConfigError("env.map.goal_radius must be in [0.5, 20] metres")
        if self.start_goal_min_dist <= 0:
            raise ConfigError("env.map.start_goal_min_dist must be > 0")
        if self.start_clearance <= 0:
            raise ConfigError("env.map.start_clearance must be > 0")
        diag = math.hypot(self.width, self.height)
        if self.start_goal_min_dist > diag - 2 * self.start_clearance:
            raise ConfigError(
                "env.map.start_goal_min_dist is larger than the map diagonal allows"
            )
        if 2 * self.start_clearance >= min(self.width, self.height) - 2:
            raise ConfigError("env.map.start_clearance is too large for the map size")


@dataclass
class CarConfig(ConfigMixin):
    """Kinematic bicycle model and actuator parameters (all SI units)."""

    length: float = 4.4
    width: float = 2.0
    wheelbase: float = 2.6
    max_speed: float = 10.0
    max_reverse_speed: float = 4.0
    accel: float = 6.0
    brake: float = 10.0
    drag: float = 0.55
    max_steer: float = 0.5
    steer_rate: float = 2.5
    steer_return_rate: float = 3.5
    throttle_rise: float = 4.0
    throttle_release: float = 2.5
    min_turn_speed: float = 0.4

    def validate(self) -> None:
        if self.length <= 0 or self.width <= 0:
            raise ConfigError("env.car.length/width must be > 0")
        if self.width >= self.length:
            raise ConfigError("env.car.width must be smaller than length")
        if not 0 < self.wheelbase <= self.length:
            raise ConfigError("env.car.wheelbase must be in (0, length]")
        if self.max_speed <= 0 or self.max_reverse_speed <= 0:
            raise ConfigError("env.car.max_speed/max_reverse_speed must be > 0")
        if self.accel <= 0 or self.brake <= 0:
            raise ConfigError("env.car.accel/brake must be > 0")
        if self.drag < 0:
            raise ConfigError("env.car.drag must be >= 0")
        if not 0 < self.max_steer < math.pi / 2:
            raise ConfigError("env.car.max_steer must be in (0, pi/2) radians")
        for name in ("steer_rate", "steer_return_rate", "throttle_rise", "throttle_release"):
            if getattr(self, name) <= 0:
                raise ConfigError(f"env.car.{name} must be > 0")
        if self.min_turn_speed < 0:
            raise ConfigError("env.car.min_turn_speed must be >= 0")


@dataclass
class ObservationConfig(ConfigMixin):
    """Sensor and observation-vector layout."""

    num_rays: int = 24
    sensor_range: float = 30.0
    ray_fov_deg: float = 220.0
    include_pose: bool = True
    include_velocity: bool = True
    include_prev_action: bool = True
    include_collision_flag: bool = True

    def validate(self) -> None:
        if not 0 <= self.num_rays <= 128:
            raise ConfigError("env.observation.num_rays must be in [0, 128]")
        if not 1.0 <= self.sensor_range <= 200.0:
            raise ConfigError("env.observation.sensor_range must be in [1, 200] metres")
        if not 0.0 < self.ray_fov_deg <= 360.0:
            raise ConfigError("env.observation.ray_fov_deg must be in (0, 360]")


@dataclass
class RewardConfig(ConfigMixin):
    """Shaped reward terms. Every term is reported separately in episode info."""

    progress_scale: float = 2.0
    goal_bonus: float = 20.0
    collision_penalty: float = 20.0
    timeout_penalty: float = 12.0
    step_penalty: float = 0.01
    idle_penalty: float = 0.02
    idle_speed_threshold: float = 0.8
    stagnation_penalty: float = 0.5
    stagnation_window: int = 25
    stagnation_min_progress: float = 0.6
    reverse_penalty: float = 0.0
    success_speed_bonus: float = 0.0
    clip_total: float = 0.0

    def validate(self) -> None:
        if self.progress_scale < 0:
            raise ConfigError("env.reward.progress_scale must be >= 0")
        if self.goal_bonus <= 0:
            raise ConfigError("env.reward.goal_bonus must be > 0")
        if self.collision_penalty < 0:
            raise ConfigError("env.reward.collision_penalty must be >= 0")
        if self.timeout_penalty < 0:
            raise ConfigError("env.reward.timeout_penalty must be >= 0")
        for name in ("step_penalty", "idle_penalty", "stagnation_penalty", "reverse_penalty"):
            if getattr(self, name) < 0:
                raise ConfigError(f"env.reward.{name} must be >= 0")
        if self.idle_speed_threshold < 0:
            raise ConfigError("env.reward.idle_speed_threshold must be >= 0")
        if self.stagnation_window < 1:
            raise ConfigError("env.reward.stagnation_window must be >= 1")
        if self.stagnation_min_progress < 0:
            raise ConfigError("env.reward.stagnation_min_progress must be >= 0")
        if self.success_speed_bonus < 0:
            raise ConfigError("env.reward.success_speed_bonus must be >= 0")
        if self.clip_total < 0:
            raise ConfigError("env.reward.clip_total must be >= 0 (0 disables clipping)")


@dataclass
class EnvConfig(ConfigMixin):
    """Complete single-environment configuration."""

    dt: float = 0.1
    substeps: int = 4
    max_steps: int = 600
    map: MapConfig = field(default_factory=MapConfig)
    car: CarConfig = field(default_factory=CarConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    def validate(self) -> None:
        if not 0.01 <= self.dt <= 0.5:
            raise ConfigError("env.dt must be in [0.01, 0.5] seconds")
        if not 1 <= self.substeps <= 40:
            raise ConfigError("env.substeps must be in [1, 40]")
        if self.max_steps < 1:
            raise ConfigError("env.max_steps must be >= 1")
        self.map.validate()
        self.car.validate()
        self.observation.validate()
        self.reward.validate()




# ---------------------------------------------------------------------------
# Learning-side configuration
# ---------------------------------------------------------------------------


@dataclass
class PPOConfig(ConfigMixin):
    """Proximal Policy Optimisation hyper-parameters."""

    hidden_sizes: List[int] = field(default_factory=lambda: [128, 128])
    activation: str = "tanh"
    learning_rate: float = 3.0e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    epochs: int = 4
    minibatch_size: int = 512
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    normalize_adv: bool = True
    lr_schedule: str = "constant"

    def validate(self) -> None:
        if not self.hidden_sizes:
            raise ConfigError("ppo.hidden_sizes must contain at least one layer")
        for size in self.hidden_sizes:
            if size < 1:
                raise ConfigError("ppo.hidden_sizes entries must be >= 1")
        if self.activation not in ACTIVATIONS:
            raise ConfigError(f"ppo.activation must be one of {ACTIVATIONS}")
        if self.learning_rate <= 0:
            raise ConfigError("ppo.learning_rate must be > 0")
        if not 0.0 < self.gamma <= 1.0:
            raise ConfigError("ppo.gamma must be in (0, 1]")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ConfigError("ppo.gae_lambda must be in [0, 1]")
        if not 0.0 < self.clip_ratio < 1.0:
            raise ConfigError("ppo.clip_ratio must be in (0, 1)")
        if self.value_coef < 0 or self.entropy_coef < 0:
            raise ConfigError("ppo.value_coef/entropy_coef must be >= 0")
        if self.epochs < 1:
            raise ConfigError("ppo.epochs must be >= 1")
        if self.minibatch_size < 1:
            raise ConfigError("ppo.minibatch_size must be >= 1")
        if self.max_grad_norm <= 0:
            raise ConfigError("ppo.max_grad_norm must be > 0")
        if self.target_kl < 0:
            raise ConfigError("ppo.target_kl must be >= 0 (0 disables early stopping)")
        if self.lr_schedule not in LR_SCHEDULES:
            raise ConfigError(f"ppo.lr_schedule must be one of {LR_SCHEDULES}")


@dataclass
class EvalConfig(ConfigMixin):
    """Periodic in-training evaluation settings."""

    enabled: bool = True
    interval: int = 10
    episodes: int = 12
    difficulties: List[str] = field(default_factory=lambda: ["easy", "medium"])
    deterministic: bool = True
    final_eval: bool = True
    final_episodes: int = 12
    final_difficulties: List[str] = field(
        default_factory=lambda: ["easy", "medium", "hard", "extreme"]
    )

    def validate(self) -> None:
        if self.interval < 1:
            raise ConfigError("eval.interval must be >= 1")
        if self.episodes < 1:
            raise ConfigError("eval.episodes must be >= 1")
        if not self.difficulties:
            raise ConfigError("eval.difficulties must not be empty")
        for difficulty in list(self.difficulties) + list(self.final_difficulties):
            if difficulty not in MAP_PRESETS:
                raise ConfigError(
                    f"eval difficulties entries must be one of {sorted(MAP_PRESETS)}"
                )
        if self.final_episodes < 1:
            raise ConfigError("eval.final_episodes must be >= 1")


@dataclass
class TrainConfig(ConfigMixin):
    """Top-level experiment configuration."""

    run_name: str = ""
    run_dir: str = "runs"
    seed: int = 7
    device: str = "auto"
    benchmark_device: bool = True
    torch_threads: int = 0
    num_envs: int = 8
    vec_backend: str = "serial"
    iterations: int = 400
    rollout_length: int = 256
    max_steps: int = 0
    checkpoint_interval: int = 20
    keep_checkpoints: int = 5
    resume: Optional[str] = None
    log_level: str = "info"
    #: Experiment logging: every session writes a full record under this root.
    record_experiments: bool = True
    #: Empty means "<parent of run_dir>/experiments", keeping tmp runs contained.
    experiments_dir: str = ""
    experiment_id: str = ""
    experiment_description: str = ""
    ppo: PPOConfig = field(default_factory=PPOConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # -- helpers ---------------------------------------------------------
    def validate(self) -> None:
        self.env.validate()
        self.ppo.validate()
        self.eval.validate()
        if self.seed < 0:
            raise ConfigError("seed must be >= 0")
        if self.device not in DEVICES:
            raise ConfigError(f"device must be one of {DEVICES}")
        if self.num_envs < 1:
            raise ConfigError("num_envs must be >= 1")
        if self.vec_backend not in VEC_BACKENDS:
            raise ConfigError(f"vec_backend must be one of {VEC_BACKENDS}")
        if self.iterations < 1:
            raise ConfigError("iterations must be >= 1")
        if self.rollout_length < 2:
            raise ConfigError("rollout_length must be >= 2")
        if self.max_steps < 0:
            raise ConfigError("max_steps must be >= 0 (0 disables the cap)")
        if self.checkpoint_interval < 1:
            raise ConfigError("checkpoint_interval must be >= 1")
        if self.keep_checkpoints < 1:
            raise ConfigError("keep_checkpoints must be >= 1")
        if self.record_experiments and self.experiment_id and not _ID_RE.match(self.experiment_id):
            raise ConfigError(
                "experiment_id may contain letters, digits, dot, dash and underscore"
            )
        if self.torch_threads < 0:
            raise ConfigError("torch_threads must be >= 0")
        samples_per_iteration = self.rollout_length * self.num_envs
        if self.ppo.minibatch_size > samples_per_iteration:
            raise ConfigError(
                f"ppo.minibatch_size ({self.ppo.minibatch_size}) exceeds the samples "
                f"collected per iteration ({samples_per_iteration}); lower it or "
                f"increase rollout_length/num_envs"
            )
        if self.log_level.upper() not in ("DEBUG", "INFO", "WARNING", "ERROR"):
            raise ConfigError("log_level must be debug/info/warning/error")




# ---------------------------------------------------------------------------
# Generic dataclass coercion with strict validation
# ---------------------------------------------------------------------------


def _field_default(f: dataclasses.Field) -> Any:
    if f.default is not dataclasses.MISSING:
        return f.default
    if f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
        return f.default_factory()  # type: ignore[misc]
    return None


def _as_sequence(value: Any, path: str) -> Sequence[Any]:
    if isinstance(value, (list, tuple)):
        return value
    raise ConfigError(f"{path}: expected a list, got {type(value).__name__}")


def _coerce(value: Any, default: Any, path: str) -> Any:
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.strip().lower() in ("true", "false", "yes", "no"):
            return value.strip().lower() in ("true", "yes")
        raise ConfigError(f"{path}: expected a boolean, got {value!r}")
    if isinstance(default, int):
        if isinstance(value, bool):
            raise ConfigError(f"{path}: expected an integer, got a boolean")
        try:
            as_float = float(value)
        except (TypeError, ValueError):
            raise ConfigError(f"{path}: expected an integer, got {value!r}") from None
        if not float(as_float).is_integer():
            raise ConfigError(f"{path}: expected an integer, got {value!r}")
        return int(as_float)
    if isinstance(default, float):
        if isinstance(value, bool):
            raise ConfigError(f"{path}: expected a number, got a boolean")
        try:
            return float(value)
        except (TypeError, ValueError):
            raise ConfigError(f"{path}: expected a number, got {value!r}") from None
    if isinstance(default, str):
        if not isinstance(value, str):
            raise ConfigError(f"{path}: expected a string, got {value!r}")
        return value
    if isinstance(default, tuple):
        seq = _as_sequence(value, path)
        if len(seq) != len(default):
            raise ConfigError(f"{path}: expected {len(default)} values, got {len(seq)}")
        return tuple(_coerce(v, d, f"{path}[{i}]") for i, (v, d) in enumerate(zip(seq, default)))
    if isinstance(default, list):
        seq = _as_sequence(value, path)
        if not default:
            # Untyped list: elements are validated by the owning dataclass.
            return list(seq)
        proto = default[0]
        return [_coerce(v, proto, f"{path}[{i}]") for i, v in enumerate(seq)]
    if default is None:
        if value is None or isinstance(value, (str, int, float, bool, list, dict)):
            return value
        raise ConfigError(f"{path}: unsupported value {value!r}")
    raise ConfigError(f"{path}: cannot coerce into {type(default).__name__}")


def _apply_map_preset(data: Dict[str, Any]) -> Dict[str, Any]:
    data = dict(data)
    difficulty = data.get("difficulty", "custom")
    if difficulty == "custom":
        return data
    if difficulty not in MAP_PRESETS:
        raise ConfigError(
            f"env.map.difficulty must be 'custom' or one of {sorted(MAP_PRESETS)}, "
            f"got {difficulty!r}"
        )
    for key, value in MAP_PRESETS[difficulty].items():
        data.setdefault(key, value)
    return data


def _build(cls: Any, data: Dict[str, Any], path: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping, got {type(data).__name__}")
    if cls is MapConfig:
        data = _apply_map_preset(data)
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ConfigError(
            f"{path}: unknown key(s) {unknown}; valid keys are {sorted(known)}"
        )
    kwargs: Dict[str, Any] = {}
    for name, f in known.items():
        if name not in data or data[name] is None:
            continue
        value = data[name]
        default = _field_default(f)
        if dataclasses.is_dataclass(default):
            kwargs[name] = _build(type(default), value, f"{path}.{name}")
        else:
            kwargs[name] = _coerce(value, default, f"{path}.{name}")
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# Load / save helpers
# ---------------------------------------------------------------------------


def _parse_override_value(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def apply_overrides(data: Dict[str, Any], overrides: Sequence[str]) -> Dict[str, Any]:
    """Apply ``a.b.c=value`` overrides to a nested config dict."""
    data = json.loads(json.dumps(data))  # cheap deep copy of plain data
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"override {item!r} must look like key.subkey=value")
        key, raw = item.split("=", 1)
        parts = [p for p in key.strip().split(".") if p]
        if not parts:
            raise ConfigError(f"override {item!r} has an empty key")
        node = data
        for part in parts[:-1]:
            child = node.get(part)
            if child is None:
                child = {}
                node[part] = child
            if not isinstance(child, dict):
                raise ConfigError(f"override {item!r} conflicts with a scalar value")
            node = child
        node[parts[-1]] = _parse_override_value(raw)
    return data


def load_config(path: Optional[str] = None, overrides: Sequence[str] = ()) -> TrainConfig:
    """Load, override and validate a training configuration."""
    data: Dict[str, Any] = {}
    if path:
        if not os.path.exists(path):
            raise ConfigError(f"config file not found: {path}")
        with open(path, "r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ConfigError(f"{path}: top level must be a mapping")
        data = loaded
    if overrides:
        data = apply_overrides(data, overrides)
    cfg = TrainConfig.from_dict(data)
    cfg.validate()
    return cfg


def save_config(cfg: TrainConfig, path: str) -> None:
    """Write a resolved configuration to disk (YAML)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg.to_dict(), handle, sort_keys=False)


def map_config_for_difficulty(base: MapConfig, difficulty: str) -> MapConfig:
    """Return a copy of ``base`` with a named difficulty preset applied.

    The preset overrides obstacle/wall layout but keeps map size and car
    clearance settings from ``base`` so that the vehicle geometry stays valid.
    """
    data = asdict(base)
    # A concrete difficulty is never mixed again (evaluation and per-episode
    # sampling both rely on this).
    data["difficulty_mix"] = []
    if difficulty == "custom":
        return _build(MapConfig, data, "env.map")
    if difficulty not in MAP_PRESETS:
        raise ConfigError(f"unknown difficulty {difficulty!r}")
    data.update(MAP_PRESETS[difficulty])
    data["difficulty"] = difficulty
    return _build(MapConfig, data, f"env.map[{difficulty}]")


def config_from_checkpoint_dict(data: Dict[str, Any]) -> TrainConfig:
    """Rebuild (and validate) the training config stored inside a checkpoint."""
    cfg = TrainConfig.from_dict(data)
    cfg.resume = None
    cfg.validate()
    return cfg

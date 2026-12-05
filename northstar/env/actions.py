"""Discrete action space and its mapping onto continuous controls.

The agent chooses one of four actions per step. Each action writes a *target*
for the vehicle's actuators, which the physics layer then approaches at a
limited rate. That keeps motion smooth while still offering exactly four
actions:

===============  =================  =================
Action           Throttle target    Steering target
===============  =================  =================
0 ``forward``    ``+1``             ``0`` (straighten)
1 ``backward``   ``-1``             ``0`` (straighten)
2 ``left``       ``0`` (coast)      ``+1`` (left lock)
3 ``right``      ``0`` (coast)      ``-1`` (right lock)
===============  =================  =================

Positive steering increases the yaw rate, i.e. turns counter-clockwise, which
is a left turn in the world coordinate system (x right, y up, angles CCW). Only
four actions exist, so a turn also lifts off the throttle; a stationary car
cannot rotate in place because the yaw rate is proportional to forward speed.
"""

from __future__ import annotations

from typing import Dict, Tuple

FORWARD = 0
BACKWARD = 1
LEFT = 2
RIGHT = 3

NUM_ACTIONS = 4
ACTION_NAMES: Tuple[str, ...] = ("forward", "backward", "left", "right")

_ACTION_TARGETS: Dict[int, Tuple[float, float]] = {
    FORWARD: (1.0, 0.0),
    BACKWARD: (-1.0, 0.0),
    LEFT: (0.0, 1.0),
    RIGHT: (0.0, -1.0),
}


def validate_action(action: int) -> int:
    """Return ``action`` as an int, raising for values outside the action space."""
    try:
        value = int(action)
    except (TypeError, ValueError):
        raise ValueError(f"action must be an integer, got {action!r}") from None
    if value < 0 or value >= NUM_ACTIONS:
        raise ValueError(f"action {value} out of range [0, {NUM_ACTIONS - 1}]")
    return value


def action_targets(action: int) -> Tuple[float, float]:
    """Map a discrete action to ``(throttle_cmd, steer_cmd)``."""
    return _ACTION_TARGETS[validate_action(action)]


def action_name(action: int) -> str:
    return ACTION_NAMES[validate_action(action)]

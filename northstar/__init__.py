"""Northstar: an autonomous-driving reinforcement learning research platform.

The package is organised as a stack of independent layers::

    sim/        2D vehicle physics, geometry and random map generation
    env/        Gym-like driving environment, sensors, observations, rewards
    rl/         PPO learner, actor-critic network, vectorised environments
    training/   experiment management, checkpoints, metrics, trainer loop
    eval/       evaluation pipeline (unseen maps, difficulty ladder)
    viz/        pygame dashboard, multi-car viewer, renderer
    cli/        command line entry points

Only the ``northstar.env`` layer knows about both simulation and learning; the
simulator itself has no dependency on numpy networks, torch or rewards.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]

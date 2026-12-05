# Northstar — Autonomous Driving RL Research Platform

A complete, tested reinforcement-learning system for autonomous driving in a 2D
top-down simulator. The agent starts from a randomly initialised network with no
knowledge of driving, learns through trial and error, and is evaluated on
randomly generated maps it has never seen.

Everything here is implemented and runnable: the simulator, the ML environment,
PPO, vectorised parallel environments, checkpointing, evaluation, a live
training dashboard and a multi-car viewer.

![tests](https://img.shields.io/badge/tests-131%20passing-brightgreen)
![python](https://img.shields.io/badge/python-3.9%2B-blue)
![torch](https://img.shields.io/badge/torch-2.0%2B-ee4c2c)

## Results (measured, not projected)

Reference run: `configs/train_default.yaml` (medium maps, 8 serial environments,
500 PPO iterations = 1.02 M environment steps, 173 s on an Apple M5), then
extended to 2,500 iterations (5.1 M steps) with the same seed and checkpoint.

<!-- RESULTS:START -->
Best checkpoint (`runs/demo/checkpoints/best.pt`, iteration 1960) scored by
`northstar-eval` on **unseen** maps, 25 episodes per difficulty (`--seed 99`,
100 episodes):

| Difficulty | Success | Collision | Timeout | Mean time | Mean path | Path efficiency |
| --- | --- | --- | --- | --- | --- | --- |
| easy | **0.40** | 0.28 | 0.32 | 23.5 s | 18.9 m | 0.87 |
| medium | **0.20** | 0.40 | 0.40 | 27.1 s | 14.6 m | 0.91 |
| hard | **0.04** | 0.52 | 0.44 | 28.3 s | 6.6 m | 0.89 |
| extreme | **0.04** | 0.48 | 0.48 | 30.0 s | 3.0 m | 0.75 |
| **all** | **0.17** | 0.42 | 0.41 | 27.2 s | 10.8 m | 0.87 |

A second independent draw (100 fresh episodes, `--seed 2024`) gave 14 % overall
(easy 0.28, medium 0.20, hard 0.00, extreme 0.08), so with 25 episodes per
row, per-difficulty rates carry roughly ±8 points of sampling noise.

During training the same agent peaked at **54 %** success on the internal
evaluation set (24 easy/medium episodes, iteration 1960). Learning is visible end
to end: window reward −25 → +27, window collision rate 1.00 → 0.62, and path
efficiency 0.87–0.91 on the episodes it completes. What it does **not** do yet is
solve cluttered maze maps — on hard/extreme maps it often stops short or grazes
a wall, so success there is near zero (see *Known limitations*). A 640-iteration
fine-tune with the timeout penalty changed nothing (14 % vs 17 % on the same
maps), which is consistent with a control/perception limit rather than a reward
bug.
<!-- RESULTS:END -->

The figures above come from `northstar-eval` on **unseen** maps; the artefacts
are `results/eval_best.json` and `results/eval_best.csv`.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install ".[all]"

# train (medium maps, 8 envs, 400 iterations, ~3 minutes on an M-series laptop)
northstar-train --config configs/train_default.yaml --run-name demo

# live metrics in another terminal
northstar-dashboard --run runs/demo

# watch the best model drive three maps at once
northstar-watch --run runs/demo --episodes 3

# score it on unseen maps across the difficulty ladder
northstar-eval --model runs/demo/checkpoints/best.pt --episodes 25 \
  --difficulties easy medium hard extreme \
  --out results/eval.json --csv results/eval.csv
```

No GPU required. CUDA is never assumed; on Apple Silicon the device is chosen by
benchmark (`auto` picks CPU for this network size because MPS is measurably
slower — see `BENCHMARKS.md`).

## What the agent sees, does and is rewarded for

| | |
| --- | --- |
| Observation | 39 normalised values: pose (4), velocity (3), goal distance and bearing (3), collision flag (1), previous action (4), 24 LIDAR rays (24) |
| Actions | 4 discrete: forward, backward, left, right (each writes a rate-limited actuator target) |
| Reward | +2 per metre of progress, +20 goal, −20 collision, −12 timeout, −0.01/step, −0.02/step while idling, −0.5 stagnation |
| Episode | 60 s maximum (`600 × 0.1 s`), ends on goal, wall collision or time limit |
| Maps | Random every episode: scattered obstacles, mazes, or a mix; verified solvable by BFS |

The physics layer is independent of the learning stack: `northstar.sim` imports
no torch and knows nothing about rewards or observations.

## Repository layout

```
Northstar/
├── configs/                     # training configurations (default/quick/hard/apple-silicon)
├── northstar/
│   ├── config.py                # typed config, presets, validation, YAML I/O
│   ├── sim/
│   │   ├── geometry.py          # OBB collision (SAT), ray casting, angles
│   │   ├── car.py               # kinematic bicycle model + actuators
│   │   ├── mapgen.py            # scatter / maze / mixed generators, solvability checks
│   │   └── world.py             # physics world, collision handling, LIDAR rig
│   ├── env/
│   │   ├── actions.py           # 4 discrete actions -> control targets
│   │   ├── observation.py       # normalised observation vector + layout
│   │   ├── rewards.py           # shaped reward with anti-exploit terms
│   │   └── driving_env.py       # reset/step API, episode summaries
│   ├── rl/
│   │   ├── policy.py            # actor-critic MLP (configurable)
│   │   ├── rollout.py           # rollout buffer, GAE, truncation handling
│   │   ├── ppo.py               # clipped PPO learner
│   │   └── vec_env.py           # serial + subprocess vectorised environments
│   ├── training/
│   │   ├── trainer.py           # training loop, eval, checkpoints, metrics
│   │   ├── checkpoint.py        # atomic saves, best-model versioning
│   │   └── run.py               # experiment directory layout
│   ├── eval/evaluator.py        # unseen-map evaluation, JSON/CSV output
│   ├── viz/                     # pygame renderer, dashboard, multi-car viewer
│   ├── cli/                     # train / evaluate / watch / dashboard / benchmark
│   └── utils/                   # logging, seeding, metrics, device selection
├── tests/                       # 131 unit / integration tests
├── README.md INSTALLATION.md ARCHITECTURE.md
├── TRAINING.md CONFIGURATION.md BENCHMARKS.md
└── pyproject.toml requirements.txt
```

## Command reference

| Command | Purpose |
| --- | --- |
| `northstar-train --config CONFIG` | train (or `--resume` an existing run) |
| `northstar-eval --model CKPT` | evaluate on unseen maps, JSON + CSV |
| `northstar-watch --model CKPT` | watch one or more agents drive (repeat `--model` to compare) |
| `northstar-dashboard --run RUN` | live training dashboard |
| `northstar-benchmark` | simulator and network throughput |
| `northstar-report --session DIR` | regenerate an experiment report from stored data |

All commands accept `--help`. Training flags include `--num-envs`,
`--iterations`, `--device`, `--vec-backend`, `--seed`, `--resume`, `--no-eval`
and `--set key=value` for any configuration entry.

## Experiment output

```
runs/<name>/
  config.yaml config.json meta.json summary.json metrics.jsonl train.log
  checkpoints/ last.pt best.pt iter_*.pt versions/v*.pt best_history.json
  eval/iter_*.json  final_eval.json  final_eval.csv
```

`best.pt` is only replaced by a strictly better evaluation score, and every
improvement is archived with its metric in the filename. `metrics.jsonl` streams
one record per iteration, which is what the dashboard tails.

Every training session additionally writes a scientific experiment record:

```
experiments/experiment_001/
  metadata.json config.json
  sessions/session_001/
    session_summary.json session_state.json
    training_metrics.csv evaluation_metrics.csv resource_metrics.csv
    evolution_metrics.csv lineage.json events.jsonl
    report.md charts/*.svg
  checkpoints/{best_model,latest_model,generation_champions}/pointer.json
  analysis/session_001/*.csv
```

`report.md` is self-contained: configuration, hardware/software provenance, PPO
hyperparameters, reward/throughput/memory curves, per-difficulty evaluation,
checkpoint hashes and an explicit list of measurements the platform cannot
provide. See [`REPORTING.md`](REPORTING.md).

## Tests

```bash
python -m pytest -q            # everything, ~2 minutes
python -m pytest -q -m "not slow"   # skip the end-to-end CLI runs
```

Coverage includes geometry and ray casting, map solvability across seeds and
difficulties, bicycle-model behaviour, all four actions, collision and goal
detection, timeouts, observation normalisation, reward anti-exploits (spinning,
standing still, oscillation), vectorised-environment independence and
serial/subprocess parity, GAE hand calculations, PPO convergence on a bandit
task, checkpoint round trips and best-model protection, configuration
validation, evaluation determinism and unseen-map seeds, per-episode difficulty
mixing, experiment-record persistence (session numbering, checkpoint hashes,
interrupted-session recovery, report regeneration), headless rendering, and a
full CLI workflow (train → evaluate → dashboard → viewer → resume).

## Benchmarks (Apple M5, 10 cores)

| | |
| --- | --- |
| Simulator, serial, 1 env | 13,049 steps/s |
| Simulator, subprocess, 8 envs | 17,313 steps/s |
| Policy inference (CPU) | 2.67 M samples/s |
| Policy inference (MPS) | 0.57 M samples/s |
| End-to-end PPO training | ~5,900 env steps/s |
| Peak RSS | ~300 MB |

Details and reproduction commands: `BENCHMARKS.md`.

## Design decisions

* **Simulator first, no ML coupling** — `northstar.sim` is pure NumPy; rewards
  and observations live one layer up so the physics can be reused by any learner
  (NEAT, SAC, …) without changes.
* **No rendering during training** — the dashboard and viewer are separate
  processes reading files and checkpoints.
* **Evaluation on unseen maps** — training and evaluation draw from disjoint
  derived seed streams, asserted by tests.
* **Anti-exploit reward** — progress measured against the best distance reached,
  idling and stagnation penalties, timeout penalty, and physics that forbid
  rotating in place.
* **Correct truncation handling** — time-limit episodes are bootstrapped in GAE
  instead of being treated as terminal.
* **Measured device choice** — `auto` benchmarks CPU vs MPS and logs the result
  instead of assuming a GPU backend is faster.

## Known limitations

* The action space is coarse (4 discrete actions); the agent must alternate
  throttle and steering, which is learnable but less precise than continuous
  control.
* Maps are static; there are no moving obstacles or other traffic.
* Training is sample-hungry: a few million steps are needed for reliable success
  on medium maps, and hard maze maps remain difficult (see the results table).
* **The learned policy stalls on cluttered maps.** On hard/extreme mazes it often
  drives a few metres and then times out (41–48 % of evaluated episodes) or
  clips a wall. The `timeout_penalty` reward term and a 640-iteration fine-tune
  reduced neither figure meaningfully; a difficulty curriculum is the most
  promising fix.
* Sensors are ideal (no noise, infinite resolution, instantaneous).
* The kinematic model has no tyre slip or lateral dynamics, and collisions are
  resolved by stopping the car rather than modelling impact physics.
* Evaluation is deterministic (argmax); stochastic-policy performance is lower.
* Reproducibility is exact for the simulator and the CPU learner, but floating
  point kernels differ across devices / torch versions.

## Recommended next improvements

1. **Continuous or hybrid action space** — separate throttle and steering heads
   (or a 3×3 discrete grid) for smoother control.
2. **Curriculum over difficulty** — start on `easy`, promote when success
   exceeds a threshold; this directly addresses the hard-map weakness.
3. **Recurrent policy** — a GRU over observations for memory in mazes.
4. **More sensors / noisy sensors** — speed-dependent ray noise to improve
   robustness and sim-to-real transfer.
5. **NEAT baseline** — the environment/observation layer is learner-agnostic,
   so a NEAT comparator can reuse it unchanged.
6. **Vectorised simulator** — batch all environments into NumPy tensors for a
   further order-of-magnitude throughput gain.
7. **Reward ablations** — a config-driven sweep over shaping terms, using the
   existing JSON/CSV evaluation outputs.

## Documentation

* [`INSTALLATION.md`](INSTALLATION.md) — setup, extras, verification, troubleshooting
* [`ARCHITECTURE.md`](ARCHITECTURE.md) — layers, physics, observation/action spaces, data flow
* [`TRAINING.md`](TRAINING.md) — algorithm, commands, monitoring, resuming, tuning
* [`CONFIGURATION.md`](CONFIGURATION.md) — every configuration key and its default
* [`BENCHMARKS.md`](BENCHMARKS.md) — measured throughput and memory on Apple Silicon
* [`REPORTING.md`](REPORTING.md) — experiment records, reports, recovery and data integrity

## License

MIT.

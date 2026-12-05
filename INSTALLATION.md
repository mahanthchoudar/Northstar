# Installation

Northstar targets macOS on Apple Silicon first, while remaining a normal
CPU-only Python project. Nothing requires CUDA.

## Requirements

| Item | Minimum | Notes |
| --- | --- | --- |
| Python | 3.9 | 3.14 is what the reference benchmarks were produced with |
| NumPy | 1.23 | |
| PyTorch | 2.0 | CPU wheel is enough; MPS is used only when it is faster |
| PyYAML | 6.0 | configuration files |
| pygame-ce | 2.4 | dashboard / viewer (optional for training and evaluation) |
| pytest | 7.0 | tests only |

Disk: ~1.5 GB for the virtual environment (torch dominates). Memory: training
with 8 environments peaks at ~480 MB RSS (measured with `/usr/bin/time -l`;
PyTorch itself accounts for roughly half of it).

## Install (recommended: virtual environment)

```bash
cd Northstar
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[all]"
```

This installs the package and registers the console commands `northstar-train`,
`northstar-eval`, `northstar-watch`, `northstar-dashboard` and
`northstar-benchmark`.

If you only need the learning stack (no windows at all):

```bash
python -m pip install .
```

> **Source checkouts.** The install is deliberately non-editable: the console
> commands then resolve a normal installed copy and work from any directory. If
> you are editing the package, re-run `python -m pip install .` after changes, or
> run from the repository root with `python -m northstar.cli.train ...`, which
> always uses the working copy.
>
> Editable installs (`pip install -e .`) are what setuptools supports best, but
> on the Homebrew Python 3.14 used here the editable import hook produced
> console scripts that failed with `ModuleNotFoundError: No module named
> 'northstar'` even though `python -m northstar...` worked. The regular install
> is the configuration verified end to end on this machine.

## Installing on Python 3.14 / macOS

`pygame` does not ship wheels for 3.14; `pygame-ce` does and is a drop-in
replacement (it imports as `pygame`). The extras above already point at
`pygame-ce`.

## Verify the installation

```bash
# imports and configuration validation
python -c "from northstar.config import TrainConfig; c=TrainConfig(); c.validate(); print('config ok')"

# full test suite (~2 minutes; includes end-to-end CLI runs)
python -m pytest -q

# hardware benchmark (no training)
northstar-benchmark --envs 1 4 8 --backends serial subprocess --steps 300
```

Expected smoke output: all tests pass, and the benchmark prints environment
steps/s plus policy samples/s for `cpu` (and `mps` on Apple Silicon).

## Headless machines / CI

Rendering needs no display when SDL's dummy driver is selected:

```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  northstar-dashboard --run runs/demo --once --headless
SDL_VIDEODRIVER=dummy northstar-watch --model runs/demo/checkpoints/best.pt \
  --episodes 1 --frames 5 --headless
```

## Troubleshooting

**`ModuleNotFoundError: No module named 'pygame'`** — install the viz extra:
`python -m pip install -e ".[viz]"` (or `pygame-ce`).

**`RuntimeError: device 'mps' requested but the MPS backend is not available`** —
your torch build has no MPS support or you are on an Intel Mac. Use
`--device cpu` (the default `auto` already falls back to CPU).

**`configuration error: ... unknown key(s)`** — configuration files are
validated strictly so typos cannot silently change an experiment. Run
`northstar-train --config configs/train_default.yaml --set key=value` with the
keys listed in `CONFIGURATION.md`.

**Training feels slow** — run `northstar-benchmark` first. On laptops, serial
environments are usually fastest; subprocess environments pay off from ~8
workers. See `BENCHMARKS.md`.

**`pygame.error: No available video device`** — you are on a headless machine;
add `--headless` (dashboard/watcher) or export `SDL_VIDEODRIVER=dummy`.

**macOS spawn warnings in subprocess mode** — `SubprocVecEnv` uses Python's
`spawn` start method (safe with torch); worker start-up costs ~0.1–0.4 s each
and is excluded from throughput measurements.

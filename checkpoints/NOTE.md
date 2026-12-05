# Checkpoint provenance

## What is here

`best_local.pt` is the highest-scoring checkpoint that exists on this machine. It comes from
the run `runs/demo` and its own record is:

| Field | Value |
|---|---|
| Source run | `runs/demo` (2500 iterations, 8 environments, `serial` backend) |
| Map difficulty | medium (`scatter`, 14 obstacles) |
| Best evaluation success | 0.5417 (13 of 24 episodes) |
| Promoted at iteration | 1,960 |
| Mean completion time at promotion | 22.28 s |
| Parameters | 22,277 (39 → 128 → 128 → 4 / 1) |
| File size | 290 KB |

`best_local_summary.json` is the full run summary the checkpoint came from, and
`best_local_config.yaml` is the exact configuration that produced it. Load the weights with:

```
northstar-eval --model checkpoints/best_local.pt --difficulties easy medium --episodes 25
```

## What is *not* here

The best checkpoint of the long training campaign — the one promoted at iteration 307,690 with
**1.000 evaluation success** (24/24 episodes on the fixed evaluation maps, 8.075 s mean
completion time) — is **not on this machine**. The archive `northstar_reports/` contains the
metrics and reports for that run (`nex_4env_66h`, experiment_012) but every
`checkpoints/versions/` directory in it is empty, and no `.pt` file was copied with it.

To use that model, copy it from the training server and replace this file:

```
# on the server, from the repository root
scp runs/nex_4env_66h/checkpoints/best.pt <you>@<this machine>:/Users/mahanth/Documents/Northstar/northstar_1/checkpoints/best.pt
```

If you do, keep `best_local.pt` alongside it rather than overwriting it, and update this note,
because the two checkpoints have very different levels of competence (0.542 against 1.000 on
the medium evaluation set).

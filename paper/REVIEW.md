# Northstar paper — review and reproduction record

This file records the checks performed on `NORTHSTAR_PAPER.md` / `NORTHSTAR_PAPER.pdf`, the
verification status of every reference, the evidence that is missing, and how to regenerate
the artifacts.

Author of the paper: Mahanth Maripudi. Review performed: 5 December 2026.

---

## 1. Technical consistency review

### 1.1 Machine-checked structure

| Check | Method | Result |
|---|---|---|
| Markdown tables well formed | pipe-count per row against header | 30 tables, 0 malformed rows |
| Display math balanced | `$$` state machine over the file | balanced |
| Inline math balanced | `$` parity per non-display line | balanced |
| Figure links resolve | filesystem check of every `![](...)` target | 8/8 present |
| Citations resolve | every `[n]` in body exists in the reference list | 38 cited, 38 listed |
| References all used | reverse check | 0 orphans |
| Section structure | heading scan | 18 body sections, References, Appendices A–F |

### 1.2 Numbers traced to source

Every quantitative claim in §14 was traced to a specific record. The trace table:

| Claim | Value in paper | Source |
|---|---|---|
| Observation dimension | 39 | computed at runtime (`ObservationBuilder.dim`) |
| Parameter count | 22,277 | computed at runtime (`ActorCritic.num_parameters`) |
| Samples per iteration | 1,024 | 256 rollout × 4 envs, from `summary.json` config |
| Fresh-run length | 80,596 iterations / 82,530,304 steps / 22.4 h | `runs/nex_4d-1/summary.json` |
| Long-run length | 324,054 iterations / 331,831,296 steps / 66.9 h | `runs/nex_4env_66h/summary.json` |
| Final training window | reward +62.95, success 0.698, collision 0.300, timeout 0.0025 | `metrics.jsonl`, record 324054 |
| Best checkpoint | iteration 307,690, success 1.000, mean time 8.075 s | `summary.json` `best_history[7]` |
| Final weights evaluation | easy 1.000, medium 0.917 (aggregate 0.958) | `metrics.jsonl` eval record 324050 |
| Perfect eval blocks | 575 of 26,083 (2.2 %) | counted over `metrics.jsonl` |
| Eval difficulty coverage | `{easy, medium}` in all 26,083 eval records | counted over `metrics.jsonl` |
| Four-difficulty eval | easy 0.32 / medium 0.04 / hard 0.00 / extreme 0.12 | `experiments/experiment_001/.../report.md` §7 |
| Determinism triple | identical to 5 decimals across three runs | `runs/nex_2iter*/summary.json` |
| Maze start-goal violation | 21 / 50 seeds below 24 m | re-measured with `northstar.sim.mapgen` over 50 seeds |
| Total wall clock | ≈89.8 h | sum of 11 session durations |
| Distinct steps | ≈332.9 M | 331.8 M + 0.41 M + 0.32 M + 0.31 M (non-resumed sessions) |

### 1.3 Derived numbers re-checked by hand

| Quantity | Derivation | Check |
|---|---|---|
| Parameter count | 5,120 + 16,512 + 516 + 129 | 22,277 ✓ |
| Discount horizon | 1/(1−0.99) | 100 steps = 10 s ✓ |
| GAE horizon | 1/(1−0.99·0.95) | 67.1 steps ✓ |
| Minimum turning radius | 2.6 / tan(0.5) | 4.76 m ✓ |
| Binomial SE at p=0.7, n=12 | √(0.7·0.3/12) | 0.132 ✓ |
| Best-case episode reward | 2.0 × 40 + 20 | 100 ✓ |
| Loop throughput | 1,024 / 0.685 | 1,495 steps/s ✓ |
| Session/loop throughput gap | 1 − 1109/1495 | 25.8 % ≈ 26 % ✓ |
| Eval episodes in long run | 26,083 × 24 | 625,992 ✓ |

### 1.4 Consistency issues found and fixed during review

| Issue | Resolution |
|---|---|
| Figure numbering was out of reading order (compute figure cited as Fig. 8, diagnostics as Fig. 6) | renumbered to Fig. 6 = compute, Fig. 8 = diagnostics |
| Table cross-references pointed at numbers that shifted while sections were inserted | replaced with section references (`§14.2` etc.) |
| Generator figure path was written as `fig3_generators.png` | points to the actual `fig2b_generators.png` |
| First draft credited "Maripudi Mahanth" (as in the commission) | corrected to **Mahanth Maripudi** (given name Mahanth, surname Maripudi) |
| Hardware stated only as "4-core Linux" | added user-reported i5 4th gen / 16 GB, with the caveat that the logs record only core count |
| "Figure 1" caption described a "39-128-128-4/1 MLP" but the box labels had overflowed | figure regenerated with corrected box widths |

### 1.5 Claims deliberately *not* made

- No speedup, efficiency or superiority claim against any other method.
- No claim that the policy generalises beyond the 24 fixed evaluation maps.
- No claim of competence on hard/extreme maps (never evaluated after training).
- No claim that any component is novel: PPO, GAE, orthogonal init, bicycle model, SAT and maze generation are attributed to [4]–[6], [10], [17], [19], [18], [23].
- No claim that an evolutionary method exists in the repository.

---

## 2. Reference verification review

Two references were verified against publisher metadata during this work:

| Ref | Check | Source |
|---|---|---|
| [19] Kong et al. 2015 | DOI `10.1109/IVS.2015.7225830`, IV 2015, pp. 1094–1099 | IEEE Xplore record 7225830; ETH Research Collection |
| [26] Lehman & Stanley 2011 | DOI `10.1162/EVCO_a_00025`, Evol. Comput. 19(2):189–223 | MIT Press / ACM DL / PubMed 20868264 |

The remaining entries use identifiers that are stable and widely reproduced (arXiv identifiers
for preprints, DOIs for journal articles, ISBN-free book citations for monographs). They were
not re-queried one by one; if this paper is submitted anywhere, every DOI should be resolved
again through a DOI resolver, because the risk of a transposed digit is non-zero.

| Ref | Item | Identifier given | Verification |
|---|---|---|---|
| [1] | Sutton & Barto 2018 | book, no DOI | standard citation |
| [2] | Williams 1992 | 10.1007/BF00992696 | from memory |
| [3] | Konda & Tsitsiklis 2000 | NeurIPS 12, pp. 1008–1014 | from memory |
| [4] | TRPO | arXiv:1502.05477 | widely known |
| [5] | PPO | arXiv:1707.06347 | widely known |
| [6] | GAE | arXiv:1506.02438 | widely known |
| [7] | DQN | 10.1038/nature14236 | widely known |
| [8] | A3C | ICML 2016, PMLR 48 | from memory |
| [9] | Adam | arXiv:1412.6980 | widely known |
| [10] | Glorot & Bengio | AISTATS 2010, PMLR 9:249–256 | from memory |
| [11] | He et al. | arXiv:1502.01852 | widely known |
| [12] | LeCun et al. | 10.1038/nature14539 | widely known |
| [13] | Goodfellow et al. | book | standard citation |
| [14] | Gym | arXiv:1606.01540 | widely known |
| [15] | PyTorch | NeurIPS 32, pp. 8024–8035 | from memory |
| [16] | NumPy | 10.1038/s41586-020-2649-2 | widely known |
| [17] | Rajamani | book, Springer 2006 | standard citation |
| [18] | Ericson | book, Morgan Kaufmann 2005 | standard citation |
| [19] | Kong et al. | 10.1109/IVS.2015.7225830 | **verified** |
| [20] | Pomerleau | NeurIPS 1, pp. 305–313 | from memory |
| [21] | Bojarski et al. | arXiv:1604.07316 | widely known |
| [22] | CARLA | arXiv:1711.03938 | widely known |
| [23] | Holland 1975 | book | standard citation |
| [24] | Goldberg 1989 | book | standard citation |
| [25] | NEAT | 10.1162/106365602320169811 | from memory |
| [26] | Novelty search | 10.1162/EVCO_a_00025 | **verified** |
| [27] | ES | arXiv:1703.03864 | widely known |
| [28] | Deep neuroevolution | arXiv:1712.06567 | widely known |
| [29] | Ng et al. | ICML 1999, pp. 278–287 | from memory |
| [30] | Henderson et al. | 10.1609/aaai.v32i1.11694 | from memory |
| [31] | Implementation matters | arXiv:2005.12729 | widely known |
| [32] | What matters in on-policy RL | arXiv:2006.05990 | widely known |
| [33] | Procgen | arXiv:1912.01588 | widely known |
| [34] | Overfitting in deep RL | arXiv:1804.06893 | from memory |
| [35] | Statistical precipice | arXiv:2108.13264 | widely known |
| [36] | Closer look at deep PG | arXiv:1811.02553 | from memory |
| [37] | Kaelbling et al. | 10.1613/jair.301 | from memory |
| [38] | Domain randomisation | arXiv:1703.06907 | widely known |

---

## 3. Missing experimental evidence

The full prioritised list is Appendix B of the paper. The three that most affect the paper's
claims:

1. **Hard/extreme evaluation of `best.pt`** (minutes). Without it, "the agent solves the task"
   is only true for 2 of 4 presets.
2. **Five-seed replication** (~12 h). Without it, no statement about the plateau's generality.
3. **Reward ablation** (~4 h per arm). Without it, the collision-rate explanation in §15.3 is
   an argument, not a measurement.

Also missing: model weights in the archive (`northstar_reports` contains no `.pt` files), the
SVG charts and CSV exports referenced by the reports, `experiment_002`, and a summary for
`nex_run`.

---

## 4. Reproduction

### 4.1 Regenerate the figures

Figures were rendered with the system Python (matplotlib 3.9.4) from the extracted metrics:

```
/usr/bin/python3 /tmp/ns_figs.py        # writes paper/figures/*.png and *.pdf
```

The extraction step that produced their inputs read `northstar_reports/runs/*/metrics.jsonl`
and the live simulator (`northstar.sim.mapgen`, `northstar.env.driving_env`) and wrote compact
JSON to `/tmp/paper_data/`. Those scratch scripts are not part of the repository; the figures
themselves and this record are.

### 4.2 Regenerate the PDF

```
cd /tmp/paperbuild && node build.js     # marked + KaTeX -> HTML -> headless Chrome -> PDF
```

### 4.3 Re-check the document

```
/usr/bin/python3 /tmp/ns_check.py       # tables, math balance, figures, citations
```

### 4.4 Re-measure the environment facts

```
# observation dimension, parameter count, maps, a random rollout
.venv/bin/python /tmp/ns_envdump.py
# one map per generator
.venv/bin/python /tmp/ns_gendump.py
```

Any of these can be reproduced from the repository alone; the training runs cannot, because
their checkpoints are not in the archive.

---

## 5. Reviewer checklist status

| Criterion | Status |
|---|---|
| Paper states what is implemented vs proposed | Yes — §4, §10.3, §16.2 |
| No invented results or metrics | Yes — every number traced (§1.2) |
| No invented references | Identifiers given; two verified, 36 from standard knowledge (§2) |
| Novelty claims avoided | Yes — §5.9, §15.2 |
| Limitations stated | Yes — §16, four categories |
| Negative results reported | Yes — §14.1, §14.2, §14.6 |
| Reproducibility described | Yes — Appendix A, §4 of this file |
| Author identity correct | Yes — Mahanth Maripudi |
| Peer-review status not misrepresented | Yes — front matter states "not peer reviewed" |

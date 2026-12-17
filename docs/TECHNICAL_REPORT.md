# DTA-JEPA — Technical Report and Empirical Audit

**Scope.** This report states what DTA-JEPA claims, what was actually measured, and how every
number can be regenerated from the raw logs in `results/`. It is the English companion to
`docs/FAQ_CN.md` and to the paper in `latex-paper/dtajepa-paper/`.

**One-line verdict.** The headline comparison is negative and reported as such; the durable
contribution is the set of five measurements (D1–D5) that constrain the design space, plus a
self-contained benchmark that runs on a laptop CPU in minutes.

---

## 1. What is being tested

A latent world model plans by rolling out a learned predictor in a compact latent space. The
predictor is normally frozen after training, so under test-time shift MPC optimises the wrong
objective. AdaJEPA showed that **one** self-supervised gradient step per MPC replan recovers
much of that loss. DTA-JEPA's hypothesis is that a *fixed one-step update* is the wrong unit of
adaptation, and replaces it with three separations:

| Separation | Mechanism |
| --- | --- |
| slow vs fast dynamics | slow **S-module** (history → dynamics context, never modified online) + fast **R-module** recursive refinement `y^(k) = y^(k-1) + g([y^(k-1), c_t], u_t)`, `k = 1..K_t`, deep supervision at every depth |
| right vs wrong | one **surprise** signal (Mahalanobis residual under the model's own Gaussian) allocates gradient steps, learning rate, refinement depth, planning conservatism, memory priority and rollback |
| this episode vs so far | persistent **episodic memory** of high-surprise transitions + a **skill bank** of fast-parameter snapshots + EWC slow consolidation at episode boundaries, inside an **anchor ball + validation-gated rollback** safety layer |

Online plasticity is confined to a rank-4 LoRA fast set on the R-module plus the encoder head:
**0.5947 M of 1.2906 M parameters** (measured from `dtajepa.models.WorldModel()`); the encoder
trunk and S-module are an immutable anchor.

## 2. Benchmark and protocol as actually run

The benchmark is self-contained (no simulator, dataset or checkpoint download): impulse-based
2D contact physics in numpy, a 64×64 software rasteriser, four shift families.

| Item | Value | Evidence |
| --- | --- | --- |
| Planner | GD (Adam on the latent cost, lr 0.1) | `results/raw.jsonl: planner` |
| MPC budget | horizon 8, chunk 5, ≤ 6 replans, 10 GD steps, goal gap 15 | `raw.jsonl` |
| Adaptation | 1 update per replan, buffer 5, lr 5e-4 / enc 1e-5 | `dtajepa/adapt.py`, `evaluate.py` |
| Episodes | 12 per (condition, seed), seeds {0, 1}; 480 episodes/method | `raw.jsonl` |
| Shift families | shape (4 train → 3 unseen), visual (6 corruptions), dynamics (mass ×0.2, damping ×20), layout (25 → 5 held-out mazes) | `dtajepa/evaluate.py::suite_specs` |
| Reference AdaJEPA budget | horizon 15, 10 replans, 40 GD steps — **not** what the reported numbers used | `docs/DTA-JEPA-v2.md` |

The archived protocol record is `configs/protocols.json`, generated from the logs themselves.

## 3. Main comparison

Episode-weighted success (%), from `benchmarks/leaderboard.json` → `suites.01_main_shift`:

| Method | Overall | Dynamics | Layout | Shape | Visual | Episodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 42.50 | 35.42 | 70.00 | 32.14 | 33.33 | 480 |
| AdaJEPA (faithful re-impl.) | 42.92 | 39.58 | 67.50 | 37.50 | 25.00 | 480 |
| DTA-JEPA | 45.21 | 40.62 | 70.00 | 32.74 | 40.62 | 480 |

- The three methods are **statistically indistinguishable** overall. Per-condition spread is
  21–23 points; with 12 episodes per condition the per-condition resolution is 8.3 points.
- The meta-learned initialisation gives **no measurable gain**: 32.14 % (meta) vs 32.74 %
  (base) on shape (`suites.04_meta_init`).
- The one pre-registered exception: under a reachable dynamics shift (damping ×5) DTA-JEPA
  reaches the goal in 41.7 % of episodes vs 33.3 % (AdaJEPA) and 16.7 % (frozen) — one
  condition, 6 episodes per method, directional only.

## 4. Diagnostics D1–D5

All numbers recomputed in `benchmarks/06_diagnostics/diagnostics.json`.

### D1 — Recursive refinement helps to depth 3, hurts at depth 4

One-step latent MSE by refinement depth on the push in-distribution transitions
(`results/calib_push.json: in_distribution.depth_curve`):

| depth | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: |
| MSE | 42.493 | 28.798 | 24.560 | 25.798 |

−42.2 % from depth 1 to depth 3, zero gradient steps, zero extra parameters; depth 4 is worse
than depth 3. **Caveat found by the same diagnostic on the maze:** under a dynamics shift the
same recursion makes error worse at every depth (97.3 → 130.5), because the iterated operator is
the wrong one. Recurse only where the operator is trustworthy.

### D2 — The variance head is rank-informative but scale-compressed

`results/calib_push.json`:

| stream | mean squared error | mean predicted variance | Spearman ρ(var, err) | relative ECE |
| --- | ---: | ---: | ---: | ---: |
| in distribution | 25.798 | 22.807 | 0.549 | 0.821 |
| unseen shape | 21.689 | 21.725 | 0.642 | 0.793 |
| blurred observations | 25.794 | 22.805 | 0.549 | 0.821 |

The variance orders errors (Spearman 0.55–0.64 on push; 0.791 in-distribution on maze) but its
scale is compressed (relative ECE 82 %): decile means 2.7–6.8 against true errors 11.7–52.0.
Consequence: **absolute-threshold allocation saturates**; only ratio-based allocation is sound.

### D3 — The anchor ball, not the learning rate, sets the effective step size

With 594.7 k fast parameters, one Adam step norm η√n_f = 0.77 ≈ anchor radius 0.8, so the
projection binds on essentially every update: 13.5 anchor projections per episode on the shape
family (31.5 on dynamics). The ablation *without* the safety layer is the best row of the
ablation table (37.50 % overall vs 31.67–34.17 % for the others), consistent with the anchor
being the de-facto controller. Adaptation consumes 18.0 % of wall time in the main sweep
(`raw.jsonl timing.adapt / wall`), vs 4.9 % for AdaJEPA.

### D4 — The visual-shift benchmark is a no-op for a latent-distance planner

Mean one-step latent error: 25.798 (clean) → 25.794 (blurred), **−0.016 %**. A planner that
computes a distance between an encoded current frame and an encoded goal frame sees the
corruption consistently in both, so all eight visual conditions collapse to the same numbers.
The visual family is not a valid shift probe for this class of planner as implemented.

### D5 — Next-step accuracy does not track planning success

Controlled sweep: four maze world models, identical lr/epochs/seed, only the straightening
weight λ differs (`results/geom/summary.json`):

| λ | pred. err | curv | sep/curv | eff. dim | succ default | succ lowMass |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 37.96 | 0.494 | 0.322 | 15.54 | 62.5 | 37.5 |
| 0.02 | 22.09 | 1.301 | 0.863 | 5.43 | 62.5 | 33.3 |
| 0.10 | 23.25 | 1.141 | 0.652 | 4.27 | 62.5 | 37.5 |
| 0.50 | 10.67 | 0.203 | 1.270 | 5.00 | 62.5 | 16.7 |

Next-step error falls 71.9 % while unshifted success is identical at every weight (15/24,
Fisher p = 1.000); mass-shift success moves non-significantly (9/24 → 4/24, p = 0.193). None of
the four geometry metrics tracks the movement. **The confounded causal claim that motivated the
straightening sweep was withdrawn in commit `c13e686`.**

## 5. Ablation

`results/ablation.jsonl`, 120 episodes per variant (2 families × 5 conditions × 12 episodes,
1 seed):

| Variant | Overall % | Dynamics | Shape |
| --- | ---: | ---: | ---: |
| DTA-JEPA w/o safety | 37.50 | 41.67 | 35.71 |
| DTA-JEPA LoRA fast set (r=4) | 34.17 | 36.11 | 33.33 |
| DTA-JEPA w/o memory | 32.50 | 38.89 | 29.76 |
| DTA-JEPA fixed K | 31.67 | 36.11 | 29.76 |
| DTA-JEPA w/o slow consolidation | 31.67 | 36.11 | 29.76 |
| DTA-JEPA w/o uncertainty allocation | 31.67 | 36.11 | 29.76 |

Six-point spread between variants is inside sampling noise at this n; these rows are reported as
inconclusive. LoRA vs direct updates are numerically equivalent after `fold_lora`, so the main
comparison isolates the *policy*, not the parameterisation.

## 6. STLS-JEPA — four repairs derived from D1–D4

STLS-JEPA (Surprise-Thresholded Latent Straightening) changes four things, each tied to a
measured failure, and nothing else. Observables were pre-registered in `docs/STLS-JEPA.md`.
264 episodes per method (shape + dynamics, seeds {0, 1}):

| Shape family | AdaJEPA | DTA-JEPA | STLS-JEPA |
| --- | ---: | ---: | ---: |
| Success % | 38.10 | 39.88 | 38.10 |
| Gradient steps / update | 1.00 | 2.32 | 1.11 |
| Mean refinement depth | — | 2.86 | 1.06 |
| Anchor projections / episode | — | 13.49 | 0.00 |

| Dynamics family | Frozen | AdaJEPA | DTA-JEPA | STLS-JEPA |
| --- | ---: | ---: | ---: | ---: |
| Success % | 17.71 | 17.71 | 17.71 | 18.75 |
| Gradient steps / update | — | 1.00 | 2.10 | 1.32 |

Every mechanism-level prediction is confirmed and **none of it transfers to planning success**
(38.10 % vs 39.88 % on shape; 18.75 % vs 17.71 % on dynamics). Calibration constants used:
`results/calib_stls.json` (τ = 1.546, q_mid = 1.273, q_high = 2.462) and
`results/calib_stls_maze.json` (τ = 2.359, q_mid = 1.276, q_high = 2.257).

## 7. What is implemented but not measured

1. **Cross-episode memory and EWC slow consolidation.** `Adapter.end_episode()` has no call
   site in `dtajepa/evaluate.py`; every episode starts from the same shared start state and
   the skill bank size stays 0 (`adapt_stats.param_mem_size = 0`). The cross-episode claims are
   **implemented, not measured**.
2. **The AdaJEPA reference budget** (horizon 15 / 10 replans / 40 GD steps). The reported
   numbers use the affordable budget of §2; `parity_curves.jsonl` only extends to 30 replans on
   shape (6 episodes per condition).
3. **The visual shift family** does not test what its name says (D4).
4. **DINOv2 / external JEPA implementations** and AdaJEPA's Fig. 6 (data scale) and Fig. 7
   (decoded imagination) are not run (see the verification table in `docs/index.html`).

## 8. Evidence strength

- Main: 480 episodes/method, but 12 episodes per condition per seed, 2 seeds → per-condition
  binomial error ±5 points (8.3-point resolution).
- Ablation: 120 episodes/variant, 1 seed → 6-point spread is noise.
- Parity sweep: 6 episodes/condition (lr, steps, buffer), 30-step curves 6 episodes/condition.
- CEM spot check: 4 episodes/condition, 4 replans.
- Every per-condition number is in `results/per_condition.csv`; every raw run is in
  `results/*.jsonl`.

## 9. Reproduction

```bash
python -m dtajepa.data
python -m dtajepa.train --data push_four_shapes_train --name push4 --epochs 6
python -m dtajepa.train --data maze_diverse_train     --name maze25 --epochs 8
python -m dtajepa.meta  --data push_four_shapes_train --base push4  --name push4_meta --iters 300
python -m dtajepa.evaluate --suite all --methods frozen adajepa dtajepa \
       --n_ep 12 --max_replans 6 --opt_steps 10 --horizon 8 --seeds 0 1
python -m dtajepa.report
python benchmarks/build_leaderboard.py --check
```

`dtajepa.evaluate` supports resumable, shardable runs (`--shard i/n`, completed condition keys are
skipped on rerun, see `--help`); a shard writes only the conditions it owns.

## 10. File-to-claim map

| Claim | File |
| --- | --- |
| Main comparison 42.50 / 42.92 / 45.21 | `results/raw.jsonl` → `benchmarks/01_main_shift/main_shift.json` |
| Ablation rows | `results/ablation.jsonl` → `benchmarks/02_ablation/ablation.json` |
| STLS mechanism confirmations | `results/stls_shape.jsonl`, `stls_dyn.jsonl`, `calib_stls*.json` |
| Meta-init no gain | `results/meta.jsonl` → `benchmarks/04_meta_init/meta.json` |
| Parity sweep / curves / CEM | `results/parity_*.jsonl` |
| D1 / D2 / D4 | `results/calib_push.json`, `results/calib_maze.json` |
| D3 | `adapt_stats` in `results/ablation.jsonl`, `results/raw.jsonl` |
| D5 | `results/geom/summary.json` |
| Protocol archive | `configs/protocols.json` |
| Leaderboard | `benchmarks/leaderboard.json` |

## 11. Relations and attribution

- **Roll-JEPA** (`github.com/teee000/Roll-JEPA`): one policy for 40 LIBERO tasks, 96.70 % over
  2,000 trials. DTA-JEPA borrows from its code: per-chunk parallel evaluation with a per-chunk
  timeout and incremental summary writes (`eval_parallel_roll_jepa.py`), config files kept beside
  the code, and the vector architecture figure. `--shard i/n` and skip-completed resume are
  DTA-JEPA's own; `configs/protocols.json` is generated from DTA-JEPA's own raw logs.
- **open_solved_jepa** (`github.com/vanwayplus/open_solved_jepa`): reproduction-and-audit
  presentation — badges, machine-readable `benchmarks/leaderboard.json`, this report, the
  Chinese FAQ, and the hard-limitations section.
- External numbers live in `benchmarks/published_baselines.json`; they are **not comparable**
  (different simulator, observation size, model scale, protocol).

## 12. Limitations (hard)

1. Screening-grade sample size (12 episodes per condition per seed; ±5 points).
2. Cross-episode mechanisms implemented but never exercised.
3. 64×64 toy benchmark; absolute success rates not comparable to the literature.
4. Budget caps the ceiling (horizon 8, 6 replans, 10 GD steps).
5. "Dual-timescale" is a computational split inside the predictor; the cross-episode slow path
   never fired in the runs.
6. The latent property that tracks planning success has not been identified among the four
   geometry metrics measured.

---

*Code and results by Hefei Jiuzhai Big Data Technology Co., Ltd. MIT license.*

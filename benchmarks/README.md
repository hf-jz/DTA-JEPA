# DTA-JEPA benchmark suite

Machine-readable results for the four shift families, the ablation, STLS-JEPA, the
meta-initialisation run, the AdaJEPA parity checks and the uncertainty diagnostics.

Every JSON here is **recomputed** from the raw per-run logs in `results/` by
[`build_leaderboard.py`](build_leaderboard.py); nothing is typed in by hand.

```bash
python benchmarks/build_leaderboard.py          # regenerate benchmarks/*.json
python benchmarks/build_leaderboard.py --check  # CI-style: nonzero exit if any file is stale
```

## 1. Spec-by-spec replication table (AdaJEPA reference vs. DTA-JEPA)

| Spec / module | AdaJEPA (reference, as re-implemented) | DTA-JEPA (this repo) | Where |
| --- | --- | --- | --- |
| Benchmark | PointMaze / PushT-style manipulation, shift families | self-contained 2D numpy benchmark, 4 shift families (shape / visual / dynamics / layout) | `dtajepa/sim.py`, `dtajepa/envs.py` |
| Observation | image + proprio | 64×64 RGB + 4-D proprio | `dtajepa/envs.py` |
| Encoder | JEPA encoder | stride-2 conv trunk from scratch, 128-d latent with LayerNorm | `dtajepa/models.py` |
| Predictor | single step predictor | slow S-module + fast recursive R-module (K ≤ 4), LoRA r=4 | `dtajepa/models.py` |
| Goal sampling | future frame of the same held-out trajectory | same convention, 25 steps ahead | `dtajepa/data.py` |
| Planner | GD (Adam, lr 0.1) on the latent cost | GD + CEM, uncertainty & support-penalised cost | `dtajepa/plan.py` |
| Online update | 1 gradient step per replan, buffer of 5 | surprise-allocated steps/lr/depth, rank-4 LoRA fast set | `dtajepa/adapt.py` |
| Safety | — | anchor ball, validation-gated rollback, EWC consolidation | `dtajepa/adapt.py` |
| Memory | — | episodic priority queue + skill bank (implemented, not exercised) | `dtajepa/adapt.py` |
| Params | — | 1.290595 M total / 0.594688 M fast | `checkpoints/` |
| Hyper-parameters used for `results/raw.jsonl` | — | horizon 8, chunk 5, ≤6 replans, 10 GD steps, GD lr 0.1, adapt lr 5e-4 / enc 1e-5 | `configs/protocols.json` |

## 2. Main comparison — `01_main_shift/main_shift.json`

Protocol: GD planner, horizon 8, chunk 5, ≤6 replans, 10 GD steps, lr 0.1, 12 episodes ×
2 seeds per condition, 480 episodes per method.

| Method | Overall % | Dynamics | Layout | Shape | Visual | Episodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 42.50 | 35.42 | 70.00 | 32.14 | 33.33 | 480 |
| AdaJEPA (re-impl.) | 42.92 | 39.58 | 67.50 | 37.50 | 25.00 | 480 |
| **DTA-JEPA** | **45.21** | 40.62 | 70.00 | 32.74 | 40.62 | 480 |

The three methods are **statistically indistinguishable overall** (per-condition spread
21–23 points, Fisher exact p = 0.193 on the pre-registered contrast; see the paper, ch. 5).
This is the negative result the repository exists to report, not a win.

Reproduce: `python -m dtajepa.evaluate --suite all --methods frozen adajepa dtajepa --n_ep 12 --max_replans 6 --opt_steps 10 --horizon 8 --seeds 0 1 --out results/raw.jsonl`

## 3. Suites

| Dir | File | Source log | What it measures |
| --- | --- | --- | --- |
| `01_main_shift/` | `main_shift.json` | `results/raw.jsonl` | Frozen vs AdaJEPA vs DTA-JEPA on all four shift families |
| `02_ablation/` | `ablation.json` | `results/ablation.jsonl` | LoRA vs direct, fixed K, no memory, no safety, no slow consolidation, no uncertainty allocation |
| `03_stls_jepa/` | `stls.json` | `results/stls_shape.jsonl` + `results/stls_dyn.jsonl` | STLS-JEPA (thresholded allocation + latent straightening) against the same baselines, with its calibration constants |
| `04_meta_init/` | `meta.json` | `results/meta.jsonl` | Meta-learned fast-parameter initialisation vs its base checkpoint |
| `05_parity/` | `parity.json` | `results/parity_curves.jsonl`, `parity_sweep.jsonl`, `parity_cem.jsonl` | AdaJEPA-Fig.9-style lr/step/buffer sweep, 30-step curves, CEM spot check |
| `06_diagnostics/` | `diagnostics.json` | `results/calib_push.json`, `calib_maze.json`, `geom/summary.json`, `ablation.jsonl` | The five measurements that constrain the design space (D1–D5 below) |

### Ablation (`02_ablation/ablation.json`, 120 episodes per variant)

| Variant | Overall % | Dynamics | Shape |
| --- | ---: | ---: | ---: |
| DTA-JEPA w/o safety | 37.50 | 41.67 | 35.71 |
| DTA-JEPA LoRA fast set (r=4) | 34.17 | 36.11 | 33.33 |
| DTA-JEPA w/o memory | 32.50 | 38.89 | 29.76 |
| DTA-JEPA fixed K | 31.67 | 36.11 | 29.76 |
| DTA-JEPA w/o slow consolidation | 31.67 | 36.11 | 29.76 |
| DTA-JEPA w/o uncertainty allocation | 31.67 | 36.11 | 29.76 |

The **ablation with the safety layer removed is the best one**, consistent with D3: at
594.7k fast parameters the anchor ball binds almost every step.

### STLS-JEPA (`03_stls_jepa/stls.json`, 264 episodes per method; per-family blocks in `adapt_stats_by_family`)

| Shape family (168 episodes per method) | AdaJEPA | DTA-JEPA | STLS-JEPA |
| --- | ---: | ---: | ---: |
| Success % | 38.10 | 39.88 | 38.10 |
| Gradient steps / update | 1.00 | 2.32 | 1.11 |
| Mean refinement depth | — | 2.86 | 1.06 |
| Anchor projections / episode | — | 13.49 | 0.00 |

| Dynamics family (96 episodes per method) | Frozen | AdaJEPA | DTA-JEPA | STLS-JEPA |
| --- | ---: | ---: | ---: | ---: |
| Success % | 17.71 | 17.71 | 17.71 | 18.75 |
| Gradient steps / update | — | 1.00 | 2.10 | 1.32 |

Every mechanism-level prediction is confirmed (shape: steps/update 2.32 → 1.11, depth 2.86 → 1.06,
anchor projections 13.5 → 0.0) and **none of it transfers to planning success**.

## 4. Diagnostics (`06_diagnostics/diagnostics.json`)

| # | Finding | Numbers |
| --- | --- | --- |
| D1 | Recursive refinement helps to depth 3 and hurts at depth 4 | MSE by depth 42.49 → 28.80 → 24.56 → 25.80; −42.2% from depth 1 to 3 |
| D2 | Variance head is rank-informative but scale-compressed | Spearman 0.549 (in-dist) / 0.642 (unseen shape); relative ECE 0.821 / 0.793; maze in-dist Spearman 0.791 |
| D3 | The anchor ball, not the learning rate, sets the step size | 594.7k fast params, η√n = 0.77 ≈ anchor radius 0.8; `ablation/ablation.json` adapt stats |
| D4 | The visual-shift benchmark is a no-op for a latent-distance planner | mean error 25.798 (clean) vs 25.794 (blurred), −0.016% |
| D5 | Next-step accuracy does not track planning success | straightening sweep: error −71.9%, unshifted success 62.5% at every λ, mass-shift success 37.5 → 33.3 → 37.5 → 16.7 |

## 5. What is NOT comparable — `published_baselines.json`

External numbers from two sibling repositories (Roll-JEPA on LIBERO 40 tasks; open_solved_jepa
on LIBERO 20-shot/10-shot) are recorded in [`published_baselines.json`](published_baselines.json)
for reference only. They use a different simulator, a different observation size, a model two
to four orders of magnitude larger, and a different evaluation protocol. **Do not place them in
the same table as the numbers above.**

## 6. Evidence strength (read before citing)

- Main sweep: 480 episodes per method but only 12 episodes per condition per seed and 2 seeds.
- Ablation: 120 episodes per variant, 1 seed → the 6-point spread between variants is inside
  sampling noise; the paper calls these rows inconclusive.
- Per-condition sampling error is ±5 points (binomial, n = 12).
- The cross-episode mechanisms (skill bank, EWC slow consolidation) were **implemented but
  never exercised** in these runs: the evaluation starts every episode from the same shared
  start state and `end_episode()` has no call site in `dtajepa/evaluate.py`.

# Project 01 (Seed-based) — results for the slides

The figures in this folder are panels cropped from `results/figs/`. The numbers come from `report.md` and match `results/comparison_results.csv` and `results/val_results.csv`.

---

## Slide 1 — Setup and the main finding
- Same graph data as Project 02: 27 Train / 9 Val / 18 Test pairs. Families: Erdős–Rényi, stochastic block, preferential attachment. n = 300 / 600 / 1000.
- Seeds are a few known correspondences, either random or chosen by highest degree, at 1%, 5% or 10% of nodes.
- **Main finding:** SGM reaches **unseeded recall 1.000 on all 216 Train+Val runs**, for every family, difficulty, seed strategy and seed level.
- **Privacy takeaway:** a few known correspondences plus the graph structure are enough to de-anonymize these graphs completely.

---

## Slide 2 — Method
Seeded graph matching: maximise `tr(A P B Pᵀ)` over permutations that keep the seed pairs fixed → Frank-Wolfe on the doubly-stochastic relaxation (gradient `A P B`, one linear assignment per step, exact line search, stop when the Frank-Wolfe gap is below 1) → final Hungarian step

- Frozen config: `init = barycentre`, `max_iter = 30`. Chosen on Train only, confirmed once on Val.
- Test predictions use **5% random seeds**. This is an assumption.
- **Tuning:** barycentre and mixed starts with 30 iterations both reach Train F1 1.000. A cap of 10 iterations gives 0.97–0.99, and the pure seed-vote start gives 0.98.
- **Optimiser check:** on every Val instance, SGM's edge agreement equals that of the true mapping. The optimiser finds the global optimum, and that optimum is the true mapping.

---

## Slide 3 — Validation results
**Val, 9 instances, mean over instances (precision, recall, F1 and coverage are all 1.000)**

| seeds | unseeded recall | Frank-Wolfe iterations | runtime (s) |
|---|---|---|---|
| random 1% | 1.000 | 7.3 | 0.39 |
| random 5% | 1.000 | 3.7 | 0.18 |
| random 10% | 1.000 | 3.3 | 0.13 |
| degree 1% | 1.000 | 6.1 | 0.30 |
| degree 5% | 1.000 | 3.3 | 0.14 |
| degree 10% | 1.000 | 3.0 | 0.12 |

Figure: `sgm_iterations.png`. Having fewer seeds doesn't lower accuracy; it only costs more iterations (about 7 at 1% vs. 3 at 5–10%).

---

## Slide 4 — Comparison with other methods (key slide)
Figures: `comparison_recall_vs_seeds.png` (main) and `comparison_per_run_1pct.png` (optional second panel)

**Mean unseeded recall, Train + Val (36 runs per cell)**

| seeds | **SGM** | greedy percolation | iterative global | one-shot seed-sim |
|---|---|---|---|---|
| 1% random | **1.000** | 0.913 | 0.848 | 0.044 |
| 1% degree | **1.000** | 0.979 | 0.916 | 0.073 |
| 5% random / degree | **1.000 / 1.000** | 1.000 / 1.000 | 0.999 / 1.000 | 0.365 / 0.566 |
| 10% random / degree | **1.000 / 1.000** | 1.000 / 1.000 | 1.000 / 1.000 | 0.681 / 0.879 |

Baselines at 5% random seeds: degree rank 0.018, seeds only 0.000.

- The methods differ only at **1% seeds**. There, SGM beats percolation on 39% of runs and is never worse.
- Percolation can fail to start with too few seeds. Its worst case is preferential attachment with 1% random seeds (0.84).
- Iterative global locks in wrong pairs early, and later rounds build on them (0.75 on preferential attachment at 1%).
- One-shot seed-sim can't tell apart nodes that touch no seed, so it is far behind at every level.

---

## Slide 5 — Runtime
Figure: `comparison_runtime.png`

| method | runtime at n = 1000 (s) |
|---|---|
| one-shot seed-sim | 0.03 |
| iterative global | 0.21 |
| **SGM (main)** | **0.54** |
| greedy percolation | 0.58 |

SGM is about as fast as percolation and much more accurate at low seed levels.

---

## Slide 6 — Limitations
- **Train and Val are at ceiling**, so they can't distinguish SGM from a perfect method. Harder cases (sparser or noisier graphs, fewer than 1% seeds) were not tested. *This is unlike Project 02, which had a noise stress test.*
- SGM is a local search on a non-convex objective. It found the global optimum on all 54 graph pairs here, but that isn't guaranteed on other graphs.
- Dense O(n²) memory and a cubic-time assignment per iteration; fine up to about n = 1000.
- It assumes A and B have the same node set and that only edges are perturbed.
- The test seed strategy and level (5% random) are assumed, and test accuracy can't be checked locally.

---

## Backup slides (only if someone asks)
- `sgm_by_family_backup.png`: SGM recall is a flat line at 1.0 for every family and seed strategy.
- `confidence_backup.png`: keeping only matches with an agreement score ≥ 8 keeps 80% of nodes at precision 1.000. Every match is already correct, so no rejection threshold is used.

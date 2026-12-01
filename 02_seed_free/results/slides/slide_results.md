# Project 02 (Seed-free) — results for the slides

The figures in this folder are panels cropped from `results/figs/`. The numbers come from `report.md` and match `results/comparison_results.csv`.

---

## Slide 1 — Setup and the main finding on the real data
- 54 graph pairs: 27 Train / 9 Val / 18 Test. Families: Erdős–Rényi, stochastic block, preferential attachment. n = 300 / 600 / 1000.
- B differs from A by only 0.05% / 0.3% / 0.55% of its edges (easy / medium / hard).

| split | precision | recall | F1 | coverage |
|---|---|---|---|---|
| Train (27) | 1.000 | 1.000 | 1.000 | 1.000 |
| Val (9) | 1.000 | 1.000 | 1.000 | 1.000 |

> The supplied splits are saturated, so I added a stress test: 2–30% extra random edge replacement on B, with the ground truth unchanged.

---

## Slide 2 — Method
Fingerprint features (degree, triangles, sorted neighbour degrees and neighbour triangle counts) → Hungarian matching → start point `P0 = 0.5·J/n + 0.5·Perm` → Frank-Wolfe on `tr(A P B Pᵀ)` → final Hungarian step

- Frozen config: `init_lambda = 0.5`, `iters = 15`, `tau = 0`. Chosen on Train only, confirmed once on Val.
- **Ablation, start point:** a uniform start (`lambda = 0`) gives Train F1 **0.82** on the real data and **0.34** at 5% noise. With no seeds, the fingerprint start is what makes FAQ work.

---

## Slide 3 — Comparison with other methods (key slide)
Figure: `comparison_f1_vs_noise.png`

**Val F1 under extra noise on B**

| method | 0 | 5% | 10% | 15% | 20% | 30% |
|---|---|---|---|---|---|---|
| **FAQ (main)** | **1.000** | **1.000** | **0.891** | 0.464 | 0.343 | 0.139 |
| bootstrap percolation | 1.000 | 0.994 | 0.728 | 0.014 | 0.015 | 0.001 |
| IsoRank | 0.927 | 0.364 | 0.183 | 0.088 | 0.041 | 0.017 |
| fingerprint + Hungarian | 0.923 | 0.342 | 0.188 | 0.106 | 0.064 | 0.026 |

- FAQ is better than bootstrap percolation on 92% of runs at 10% noise.
- Bootstrap collapses after 5% noise because wrong fingerprint seeds spread errors through the percolation.
- Methods that use only local features (IsoRank, fingerprint + Hungarian) are already weak at 2–5% noise.

---

## Slide 4 — Results by graph family
Figure: `faq_by_family.png`

**FAQ F1, Train + Val**

| family | 0 | 5% | 10% | 15% | 20% | 30% |
|---|---|---|---|---|---|---|
| preferential attachment | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.55 |
| stochastic block | 1.00 | 1.00 | 1.00 | 0.36 | 0.02 | 0.01 |
| Erdős–Rényi | 1.00 | 1.00 | 0.67 | 0.10 | 0.01 | 0.01 |

- The hubs in preferential-attachment graphs make nodes easy to tell apart.
- Erdős–Rényi graphs have no structure beyond degree statistics that breaks their symmetries, so they fail first.

---

## Slide 5 — Runtime and test submission
Figure: `comparison_runtime.png`

| method | runtime at n = 1000 (s) |
|---|---|
| fingerprint + Hungarian | 0.10 |
| **FAQ (main)** | **0.24** |
| bootstrap percolation | 1.47 |
| IsoRank | 1.74 |

FAQ runtime: about 0.01 s at n = 300, 0.06 s at n = 600, and 0.24 s at n = 1000.

**Test:** 18 prediction files, all pass the format checks, coverage 1.0 on every instance, at most 0.2 s per instance. A label-free check shows matched pairs preserve **≥ 99.4%** of A's edge neighbourhoods. The test ground truth is hidden.

---

## Slide 6 — Limitations
- The method ranking relies on my own synthetic noise model (uniform edge replacement, one seed per instance, no confidence intervals).
- FAQ is a local search on a non-convex objective. Without seeds it depends on the fingerprint start, and under heavy noise it settles in wrong optima.
- It assumes A and B have the same node set, so it doesn't handle added or missing nodes.
- The dense n×n matrices and O(n³) assignment step limit it to roughly n ≤ 1000–2000.

---

## Backup slides (only if someone asks)
- `confidence_backup.png`: rejecting pairs by consistency votes. Pairs with more than 32 votes are always correct, but precision doesn't rise steadily as you reject more, so a vote threshold is only a coarse rule.
- `comparison_per_instance_backup.png`: FAQ vs. bootstrap F1 for each instance at 10% noise.
- `faq_train_vs_val_backup.png`: the Train and Val curves overlap, so the method isn't overfitting.
- FAQ-seeded percolation (ablation): Val F1 0.521 / 0.335 / 0.222 at 15 / 20 / 30% noise. The gain over FAQ is small and inconsistent, and its settings were picked after seeing Val results.

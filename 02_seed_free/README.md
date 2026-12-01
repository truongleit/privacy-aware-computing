# Project 02: Seed-free Graph De-anonymization

Recover the one-to-one node correspondence between an anonymized graph A and an auxiliary graph B using graph structure alone: no seed pairs are given.

**Main method:** Frank-Wolfe QAP matching (FAQ) started from a structural-fingerprint matching, implemented from scratch in numpy/scipy.
**Headline result:** precision, recall, F1 and coverage 1.000 on all Train (27) and Val (9) instances; F1 stays at 1.000 up to 5% extra edge noise in a robustness stress test.

## Task

- 27 Train / 9 Val / 18 Test graph pairs (data version v4). Families: Erdős–Rényi, stochastic block, preferential attachment. Sizes 300 / 600 / 1000 nodes.
- B has 0.05% / 0.3% / 0.55% of its edges replaced (easy / medium / hard).
- Train/Val have `ground_truth.csv`; Test truth is hidden and scored by the instructor.
- Metrics: precision, recall, F1, coverage, averaged across instances.
- Tune on Train/Val only and freeze settings before Test. Using another project's seed files is not allowed.

Full brief: [PROJECT_INSTRUCTIONS.txt](PROJECT_INSTRUCTIONS.txt).

## Approach

1. **Fingerprints:** per-node degree, triangle count, sorted neighbour degrees and sorted neighbour triangle counts; block-wise L1 distance, matched with the Hungarian algorithm.
2. **FAQ:** maximize `tr(A P B Pᵀ)` over the doubly-stochastic relaxation with Frank-Wolfe, starting from `P0 = (1 − λ)·J/n + λ·Perm_fingerprint`, then project to a permutation.
3. **Confidence:** number of consistent neighbour pairs per match; matches below `tau` can be rejected.

Frozen config ([config.json](config.json)): `init_lambda=0.5`, `iters=15`, `tau=0` (no rejection).

Because the supplied splits are saturated, methods are tuned and compared on a **robustness stress test** (my own addition): extra random edge replacement on B (2–30%) with the truth unchanged.

| Val F1 under extra noise | 0 | 5% | 10% | 15% | 30% | runtime n=1000 |
|---|---|---|---|---|---|---|
| **FAQ (main)** | 1.000 | 1.000 | 0.891 | 0.464 | 0.139 | 0.24 s |
| bootstrap percolation | 1.000 | 0.994 | 0.728 | 0.014 | 0.001 | 1.47 s |
| IsoRank | 0.927 | 0.364 | 0.183 | 0.088 | 0.017 | 1.74 s |
| fingerprint + Hungarian | 0.923 | 0.342 | 0.188 | 0.106 | 0.026 | 0.10 s |

Preferential-attachment graphs stay at 1.000 up to 20% noise; Erdős–Rényi graphs are the hardest because nothing beyond degree statistics breaks their symmetries.

## Contents

| Path | What it is |
|---|---|
| [solution.ipynb](solution.ipynb) | All code and outputs: fingerprints, FAQ, alternatives, stress test, tuning, Test predictions |
| [report.md](report.md) | Write-up: method, results, comparison, analysis, limitations |
| [config.json](config.json) | Frozen settings used for Test |
| `results/` | Per-instance metrics (`train_results.csv`, `val_results.csv`, `comparison_results.csv`, `test_summary.csv`) and `figs/` |
| `predictions/<instance>/predictions.csv` | Test submissions (18 files, columns `node_a,node_b`) |
| `student/seed_free/{train,val,test}/` | Supplied data (not tracked in git) |

## Running

Use the shared venv at the repo root (`pip install -r ../requirements.txt`) or the conda env:

```bash
conda env create -f environment.yml
```

```bash
conda activate privacy_projects
```

Then open `solution.ipynb` and run all cells from this folder. The data must be present under `student/seed_free/`.

## Limitations

- Tuning and the method ranking rely on the synthetic stress test, whose noise model (uniform edge replacement) is an assumption.
- Without seeds, FAQ depends on the fingerprint start and can settle in wrong optima under heavy noise.
- Dense n × n matrices and an O(n³) assignment per iteration limit scale to roughly n = 1000–2000.
- Assumes the same node set in A and B and edge-only noise.

Rules: own implementation only; never search for hidden mappings or the teacher's generators.

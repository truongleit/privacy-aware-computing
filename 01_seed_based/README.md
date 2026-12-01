# Project 01: Seed-based Graph De-anonymization

Recover the one-to-one node correspondence between an anonymized graph A and an auxiliary graph B, given a small set of known seed pairs.

**Main method:** Seeded Graph Matching (SGM) with Frank-Wolfe, implemented from scratch in numpy/scipy.
**Headline result:** unseeded recall 1.000 on all 216 Train+Val runs (every family, difficulty, seed strategy and seed level, down to 1% seeds).

## Task

- 27 Train / 9 Val / 18 Test graph pairs (data version v4). Families: Erdős–Rényi, stochastic block, preferential attachment. Sizes 300 / 600 / 1000 nodes.
- Train/Val have `ground_truth.csv`; Test truth is hidden and scored by the instructor.
- Compare **random** vs **high-degree** seed selection at **1%, 5%, 10%** (5% is the primary comparison), and report recall on unseeded nodes.
- Metrics: precision, recall, F1, coverage, unseeded recall, averaged across instances (not pooled over nodes).
- Tune on Train/Val only and freeze settings before Test.

Full brief: [PROJECT_INSTRUCTIONS.txt](PROJECT_INSTRUCTIONS.txt). Step-by-step notebook guide: [GUIDE.md](GUIDE.md).

## Approach

SGM maximizes edge agreement `trace(A P B Pᵀ)` over permutations `P` that contain the seed pairs. The unseeded block is relaxed to a doubly-stochastic matrix and optimized with Frank-Wolfe (one `linear_sum_assignment` per step, exact line search), then projected back to a permutation. Each match's confidence is its number of agreeing neighbour pairs.

Frozen config ([config.json](config.json)): `init=bary`, `max_iter=30`; Test predictions use 5% random seeds.

Compared against greedy percolation, iterative global assignment, one-shot seed-similarity, and degree-rank / seeds-only baselines. SGM ties percolation at 5%+ seeds and beats every alternative at 1% seeds.

| seeds (Train+Val, unseeded recall) | SGM | greedy percolation | iterative global | one-shot seed-sim |
|---|---|---|---|---|
| 1% random | **1.000** | 0.913 | 0.848 | 0.044 |
| 1% degree | **1.000** | 0.979 | 0.916 | 0.073 |
| 5% random | **1.000** | 1.000 | 0.999 | 0.365 |

Runtime at n = 1000: about 0.5 s per pair.

## Contents

| Path | What it is |
|---|---|
| [solution.ipynb](solution.ipynb) | All code and outputs: loading, metrics, SGM, alternatives, tuning, Test predictions |
| [report.md](report.md) | Write-up: method, validation results, comparison, analysis, limitations |
| [config.json](config.json) | Frozen settings used for Test |
| `results/` | Per-instance metrics (`train_results.csv`, `val_results.csv`, `comparison_results.csv`) and `figs/` |
| `predictions/<instance>/predictions.csv` | Test submissions (18 files, columns `node_a,node_b`) |
| `student/seed_based/{train,val,test}/` | Supplied data (not tracked in git) |

## Running

Use the shared venv at the repo root (`pip install -r ../requirements.txt`) or the conda env:

```bash
conda env create -f environment.yml
```

```bash
conda activate privacy_projects
```

Then open `solution.ipynb` and run all cells from this folder. The data must be present under `student/seed_based/`.

## Limitations

- Train/Val are at ceiling, so they cannot separate SGM from any other perfect method; sparser or noisier regimes were not tested.
- Dense O(n²) memory and a cubic assignment per iteration; fine up to roughly n = 1000.
- Assumes the same node set in A and B and edge-only noise.

Rules: own implementation only; never search for hidden mappings or the teacher's generators.

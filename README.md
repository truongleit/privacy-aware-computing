# Privacy Attacks on Graphs, Models and Gradients

Four privacy-attack projects for CSC 8228 (Privacy-Aware Computing): de-anonymizing graphs, inferring training-set membership, and reconstructing private images from differentially private training updates. Every algorithm, metric and attack is implemented from scratch with NumPy, SciPy and PyTorch.

The combined write-up is [final_report.pdf](final_report.pdf) (source: [final_report.tex](final_report.tex), figures in `figs/`).

## Projects

| # | Project | Attack | Headline result |
|---|---|---|---|
| 1 | [Seed-based graph de-anonymization](01_seed_based/) | Seeded Graph Matching (Frank-Wolfe) | 100% of unseeded nodes recovered on all Train/Val runs, even with only 1% seeds |
| 2 | [Seed-free graph de-anonymization](02_seed_free/) | FAQ started from structural fingerprints | F1 1.000 on real data; F1 0.89 with 10% extra edge noise |
| 3 | [Membership inference and early stopping](03_membership_inference/) | Loss threshold and shadow-trained logistic attack | AUC up to 0.78; early stopping lowers it by 0.03–0.09 with no accuracy loss |
| 4 | [Image reconstruction from DP updates](04_dp_reconstruction/) (bonus) | Gradient matching, with and without a public image prior | Exact without noise; under DP (ε ≤ 16) no better than public class templates |

Each project folder has its own README, a `solution.ipynb` with all code and outputs, a `report.md`, and a `config.json` with the settings frozen before Test.

## Protocol

All four projects follow the same rule: tune only on Train/Validation (or shadow) data, write the chosen settings to `config.json`, and only then predict on the hidden Test data. Test ground truth is held by the instructor.

## Takeaways

- **Structure is identity.** Graph structure alone, with a few seeds or none, fully de-anonymizes these networks. Removing names is not anonymization.
- **Global objectives beat greedy propagation.** In both graph projects the Frank-Wolfe QAP solver was more robust than percolation in the hard regimes (1% seeds, 10%+ noise).
- **Overfitting leaks.** The membership signal is the generalization gap. Early stopping lowers average-case AUC but not low-FPR leakage, so it is no substitute for a formal guarantee.
- **Formal DP works, at a price.** Reconstruction is exact without noise and collapses to class templates under DP, but the same noise drives model accuracy toward chance at small ε.

## Setup

The notebooks run in a shared Python 3.13 venv at the repo root:

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Each project also has an `environment.yml` for a conda env (`privacy_projects`), which covers projects 1 and 2 but does not include PyTorch, which projects 3 and 4 need. Project 3 uses Apple MPS when it is available.

Open a project's `solution.ipynb` and run all cells from inside that project folder. The supplied datasets (`student/`, `data/`, `validation/`, `observations/`, `public.npz`) must be in place.

## Layout

```
.
├── 01_seed_based/            Project 1
├── 02_seed_free/             Project 2
├── 03_membership_inference/  Project 3
├── 04_dp_reconstruction/     Project 4 (bonus)
├── figs/                     Figures used in the final report
├── final_report.tex / .pdf   Combined report
└── requirements.txt          Shared dependencies
```

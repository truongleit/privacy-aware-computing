# Project 03: Membership Inference and Early Stopping

Infer whether a record was in a target model's training set from its predicted class probabilities and known label, and measure whether early stopping works as a defense.

**Attacks:** a negative-cross-entropy loss threshold and a shadow-trained logistic classifier.
**Headline result:** attack AUC 0.72–0.78, clearly above chance, but TPR at 5% FPR is only 0.07–0.12. Early stopping lowers AUC by 0.03–0.09 on every seed at no accuracy cost, yet does not reduce low-FPR leakage.

## Task

- Data: scikit-learn Digits (1797 records, 8×8 = 64 pixels, 10 classes) from the supplied `data/digits/digits.csv`.
- Disjoint stratified pools: target train / val / test 100 each, shadow pool 1200 (900 attack-training + 300 calibration).
- Target model: MLP with hidden layers (64, 32). Compare **fixed 600 epochs** against **early stopping** on validation loss (patience 10).
- Choose attack models and thresholds on shadow data only and freeze them before evaluating the target.
- Attack Test: 100 target-train members vs 100 target-test nonmembers.
- Metrics: ROC-AUC, TPR at FPR ≤ 5%, target train/test accuracy; seeds 42, 43, 44 with mean ± std.

Full brief: [PROJECT_INSTRUCTIONS.txt](PROJECT_INSTRUCTIONS.txt).

## Approach

- **Models:** PyTorch MLP 64→64→32→10 (ReLU, Adam lr 1e-3, batch 32) on Apple **MPS**; a `StandardScaler` is fit on each model's own 100 training rows.
- **Shadows:** three attack-training shadows plus one calibration shadow, each mirroring the target (100 members / 100 val / 100 nonmembers) and trained under the same regime.
- **Logistic attack features:** true-label probability, loss, entropy, max confidence, correctness, optionally the one-hot task label. `C` and the feature set are chosen by calibration AUC.
- **Thresholds:** the calibration-ROC point with the highest TPR at FPR ≤ 5%. All choices and coefficients are written to [config.json](config.json) before any target model exists.

| regime | attack | AUC | TPR @ 5% FPR (ROC) | target test acc |
|---|---|---|---|---|
| fixed 600 | loss | 0.753 ± 0.016 | 0.070 ± 0.010 | 0.88 ± 0.05 |
| fixed 600 | logistic | **0.782 ± 0.021** | 0.123 ± 0.045 | |
| early stop | loss | 0.719 ± 0.005 | 0.113 ± 0.025 | 0.87 ± 0.06 |
| early stop | logistic | 0.725 ± 0.025 | 0.103 ± 0.060 | |

Mean ± std over seeds 42/43/44. The logistic attack's gain comes almost entirely from the task label (per-class loss offsets). Early stopping halts at 73–90 epochs, but train accuracy is still 1.00, so the generalization gap does not shrink.

## Contents

| Path | What it is |
|---|---|
| [solution.ipynb](solution.ipynb) | All code and outputs: splits, target and shadow training, attacks, evaluation (runs in about 40 s) |
| [report.md](report.md) | Write-up: protocol, results, analysis of the attack and the defense, limitations |
| [config.json](config.json) | Frozen attack settings, thresholds and logistic coefficients per seed and regime |
| `results/` | `attack_results.csv`, `target_accuracy.csv`, `shadow_models.csv`, `attack_selection.csv`, summaries, and `figs/` (ROC curves, learning curves, loss histograms) |
| `data/digits/` | Supplied CSV and source metadata |

## Running

Use the shared venv at the repo root, which includes PyTorch:

```bash
pip install -r ../requirements.txt
```

Then open `solution.ipynb` and run all cells from this folder. The notebook uses MPS when available; MPS kernels are not bit-for-bit deterministic, so reruns can differ in the last digits.

## Limitations

- Only 100 members and 100 nonmembers per seed: any TPR@5% figure carries about ±0.1 uncertainty, so low-FPR differences between regimes are not significant.
- The best logistic `C` (10) sits at the edge of the grid.
- Stronger defenses (L2, dropout, label smoothing, DP-SGD) and per-record attacks such as LiRA were not tried.

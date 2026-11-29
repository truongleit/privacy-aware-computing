# Project 03 Report: Membership Inference and Early Stopping

The code and full outputs are in `solution.ipynb`; frozen attack settings are in `config.json`.
- Per-seed metrics: `results/attack_results.csv` and `results/target_accuracy.csv`.
- Shadow models and attack selection: `results/shadow_models.csv` and `results/attack_selection.csv`.
- Mean ± std tables: `results/summary.csv` and `results/target_accuracy_summary.csv`.
- Figures: `results/figs/`.

Environment: the shared venv at the repo root (`requirements.txt`, Python 3.13). The MLP is PyTorch on **MPS**. The whole notebook runs in about 40 s.

## Data and protocol
- **Data:** scikit-learn Digits from the supplied CSV: 1797 records, 64 pixels, 10 classes. The class column is named `income` in the CSV; it holds the digit and is renamed `label`. Deduplication on pixels removed 0 rows.
- **Pools (per seed, stratified, disjoint and asserted):** target train 100, target val 100, target test 100, shadow 1200. The remaining 297 records are unused.
- **Shadow pool:** 900 attack-training records and 300 calibration records.
  - The 900 form three shadows of 300 each.
  - The 300 form one calibration shadow.
  - Every shadow mirrors the target: 100 train (members), 100 val (used only for early stopping) and 100 out (nonmembers).
- **Model:** MLP 64→64→32→10 with ReLU, Adam (lr 1e-3), batch 32 and cross-entropy. A `StandardScaler` is fit on each model's own 100 training rows only.
  - **fixed:** 600 epochs.
  - **early:** stop after validation loss has not improved for 10 epochs, then restore the best weights.
  - Shadows are trained under the same regime as the target they imitate.
- **Attacks:**
  - **Loss attack:** score = −CE(true label).
  - **Logistic attack:** standardised logistic regression on 600 shadow records (3 × 100 members + 3 × 100 nonmembers). Features are true-label probability, loss, entropy, max confidence and correctness, optionally plus the one-hot task label.
- **Selection and freeze:**
  - Logistic `C` ∈ {0.01, 0.1, 1, 10} and the feature set (with or without the label) are chosen by AUC on the calibration shadow.
  - Both attacks' decision thresholds are the calibration-ROC point with the highest TPR at FPR ≤ 5%.
  - All choices and the logistic coefficients are written to `config.json` before any target model exists. Target evaluation reads them back from the file (an assert guards the order).
- **Attack Test:** 100 target-train members and 100 target-test nonmembers. Target val is excluded.
- **Seeds:** 42, 43 and 44. The seed drives the splits and all model initialisations. All seeds are reported.

**Frozen choices** (`config.json`): the logistic attack chose `base+label` with C = 10 in 5 of 6 cases. The exception is seed 42 / early, which chose C = 0.1. For seed 44 / early it chose `base` without the label.

## Results (mean ± std over seeds 42/43/44)

**Target task**
| regime | epochs | train acc | test acc | gap |
|---|---|---|---|---|
| fixed 600 | 600 | 1.000 ± 0.000 | 0.880 ± 0.050 | 0.120 ± 0.050 |
| early stopping | 83 ± 9 | 1.000 ± 0.000 | 0.870 ± 0.060 | 0.130 ± 0.060 |

**Attack Test.** In the table:
- "ROC TPR@5%" is read off the test ROC, so it is an oracle threshold.
- "frozen TPR / FPR" is what the threshold fixed on calibration actually achieves.

| regime | attack | AUC | ROC TPR@5% | frozen TPR | frozen FPR | calib AUC |
|---|---|---|---|---|---|---|
| fixed | loss | 0.753 ± 0.016 | 0.070 ± 0.010 | 0.083 ± 0.057 | 0.053 ± 0.040 | 0.722 ± 0.024 |
| fixed | logistic | **0.782 ± 0.021** | 0.123 ± 0.045 | 0.170 ± 0.040 | 0.070 ± 0.010 | 0.779 ± 0.018 |
| early | loss | 0.719 ± 0.005 | 0.113 ± 0.025 | 0.160 ± 0.151 | 0.090 ± 0.089 | 0.696 ± 0.033 |
| early | logistic | 0.725 ± 0.025 | 0.103 ± 0.060 | 0.193 ± 0.124 | 0.107 ± 0.040 | 0.731 ± 0.028 |

Per-seed AUC drop from early stopping (fixed minus early):
- Loss attack: 0.031 / 0.047 / 0.025.
- Logistic attack: 0.047 / 0.036 / 0.089.

The drop is positive in all 6 cases.

The 95% bootstrap intervals for ROC TPR@5% (members and nonmembers resampled separately) are wide. Typical intervals are 0.02-0.22 and 0.01-0.36.

Figures:
- `results/figs/roc.png`: ROC curves, linear and log-log.
- `results/figs/learning_curves.png`: target learning curves with the early-stop epoch marked.
- `results/figs/loss_hist.png`: member vs nonmember loss distributions.

## Analysis
- **The attack works on average but is weak where it matters.**
  - AUC is 0.72-0.80, clearly above 0.5.
  - The signal is the generalisation gap. Every model reaches 100% train accuracy on its 100 records, while test accuracy is 0.81-0.93. The roughly 12% of nonmembers that are misclassified have losses of 0.1-10, while almost every member has a loss below about 1e-3 (fixed) or 0.3 (early). That cleanly separates the high-loss tail.
  - At low FPR the attack is barely better than chance: TPR@5% is 0.07-0.12 against a random baseline of 0.05. Most nonmembers are easy digits that the model also classifies with near-zero loss, so the lowest-loss records are a mix of both groups (`loss_hist.png`).
  - The attack is good at saying "this record is *not* a member" and poor at confidently saying "member".
- **The shadow logistic attack beats the raw loss threshold** on AUC for the fixed regime (0.782 vs 0.753; it is higher on every seed). Almost all of the gain comes from the one-hot task label. Calibration AUC was 0.70-0.72 without the label and 0.73-0.78 with it, so the classifier learns per-class loss offsets: on harder digits a moderate loss is not evidence of non-membership. Under early stopping the gain shrinks to 0.006 AUC.
- **Shadows transfer well.** Calibration AUC (0.72 ± 0.02 loss / 0.78 ± 0.02 logistic, fixed) is close to target AUC (0.75 / 0.78). That fits the protocol: shadows have the same size, architecture, regime and data distribution as the target.
- **Early stopping as a defense: a modest AUC reduction at no utility cost.**
  - Training stops after 73-90 epochs instead of 600. Test accuracy is unchanged (0.87 vs 0.88, within seed noise).
  - AUC drops by 0.03-0.09 for both attacks on every seed.
  - The mechanism is visible in `learning_curves.png`. At the early-stop epoch, member losses are around 1e-2 instead of 1e-4, so the members' loss distribution is pushed towards the nonmembers'.
  - Early stopping does **not** stop memorisation in this setting. Train accuracy is still 1.00 at the stop epoch: 100 records are fitted within about 40 epochs, before validation loss bottoms out, and the generalisation gap is unchanged (0.12 vs 0.13).
  - It also does not reduce low-FPR leakage. TPR@5% is 0.11 / 0.10 under early stopping vs 0.07 / 0.12 under fixed training, a difference well inside the bootstrap intervals.
  - So, as the instructions anticipated, early stopping improves the average-case metric but not the worst-case one.
- **Frozen thresholds and low-FPR uncertainty.**
  - With 100 nonmembers, one false positive moves FPR by 1%. A threshold chosen at 5% FPR on 100 calibration nonmembers therefore realises 1-19% FPR on the target (mean 5-11%).
  - The early-stopping loss threshold is the least stable: its seed-42 threshold gives 19% FPR. Members' losses are close to the nonmember mode there, so a small shift in the threshold moves many records.
  - Any TPR@5% claim here carries roughly ±0.1 of uncertainty. Differences in that metric between regimes and attacks are not significant at this sample size. The AUC differences are consistent across seeds.
- **Reproducibility:** the device is MPS (`config.json` records it). Data splits and initialisations are seeded, but MPS kernels are not bit-for-bit deterministic, so a rerun can differ slightly in the last digits. AUC std across seeds is 0.005-0.025.

## Limitations and possible extensions
- Only 100 members and 100 nonmembers per seed, with 3 seeds. More seeds, or repeated target retraining with fresh splits, would tighten the low-FPR estimates.
- The logistic grid's best `C` sits at the edge of the grid (10). A wider grid might add a little, but calibration AUC was flat in `C` for the `base` set.
- Early stopping alone barely changes the generalisation gap. Stronger defenses could be compared under the same protocol: L2 / dropout, smaller hidden layers, label smoothing, or DP-SGD. So could per-example-difficulty attacks (for example LiRA-style per-record calibration with many shadows), which target the weak low-FPR regime.

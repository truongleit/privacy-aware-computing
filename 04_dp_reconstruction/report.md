# Project 04 Report: Image Reconstruction from Ten Parameter Updates under DP

**Where things are**
- Code and full outputs: `solution.ipynb`.
- Frozen attack settings: `config.json`.
- Hidden-Test submissions: `predictions/seed{42,43,44}/batch{1,2,4}_eps_4.npz`. Each holds only the key `images`, with shape (trials, B, 64) and finite values in [0, 1].
- Tables:
  - `results/validation_results.csv` (per image) and `results/validation_summary.csv`;
  - `results/tuning.csv`, `results/convergence.csv` and `results/endpoint_vs_full.csv`;
  - `results/utility_{validation,test}.csv`;
  - `results/test_diagnostics.csv` and `results/test_summary.csv`.
- Figures: `results/figs/`.

**Environment:** the shared repo-root venv (`requirements.txt`, Python 3.13). The attack uses torch autograd (float64, CPU) and SciPy L-BFGS-B. The whole notebook runs in about 3 minutes.

## Threat model and data
- **Model:** public softmax classifier θ₀ = (W ∈ ℝ^{10×64}, b ∈ ℝ^{10}). One private batch of B ∈ {1, 2, 4} images is reused for 10 SGD steps with lr 0.1.
- **Attacker knowledge:** the labels, lr, clip norm, σ, and all 11 states θ₀…θ₁₀. Every trial restarts from θ₀ (asserted).
- **Public data:**
  - 800 prior images, used to fit class-conditional pixel means and variances;
  - 200 calibration images, used only for utility accuracy.
- **Validation:** 5 scenarios (non-private, clip-only, ε = 16/4/1) × B ∈ {1, 2, 4}, with 20/10/5 trials. Every file holds the same 20 public images.
- **Test:** ε = 4 only, seeds 42/43/44, with 100/50/25 trials for B = 1/2/4. That is 100 private images per file, reused across B and seeds.

## Derivation
**Observed gradients.** SGD gives θ_{t+1} = θ_t − lr·(ḡ_t + n_t), so g_t = (θ_t − θ_{t+1})/lr for t = 0…9. This is a noisy gradient evaluated at a known state θ_t.

The endpoint difference (θ₀ − θ₁₀)/lr is a *sum* of gradients taken at ten different states. It is not one gradient, and is used only in the investigation below.

**Softmax gradient.** For an example (x, y), with p = softmax(Wx + b) and e = p − onehot(y):
- ∂ℓ/∂W = e xᵀ and ∂ℓ/∂b = e;
- the per-example vector [e xᵀ, e] is clipped to norm C, the B vectors are averaged, and N(0, σ²I) is added.

**B = 1 closed form.** (∂W)_{k,:} = e_k·x and ∂b_k = e_k, so x = (∂W)_k / ∂b_k for every row k at every step. Clipping scales both by the same factor, so the ratio is still exact. We pool by least squares: x = Σ_{t,k} ∂b_{t,k}·∂W_{t,k} / Σ_{t,k} ∂b_{t,k}².

**Attack objective.** The observed θ_t are fixed inputs: the candidate is not re-simulated through training.

J(X) = Σ_t ‖ĝ_t(X; θ_t) − g_t‖²/2 + factor·σ²·Σ_{i,j} (x_ij − μ_{y_i,j})² / (2(v_{y_i,j} + 10⁻³))

- **plain** = factor 0.
- **prior** = factor > 0, tuned on validation. Factor 1 is the exact Gaussian MAP.
- When σ = 0 the prior term vanishes, so prior and plain coincide for the non-private and clip-only scenarios.
- **public_mean** outputs μ_y and ignores every update.

**Optimiser.** L-BFGS-B over pixels in [0, 1], up to 2000 iterations, ftol 1e-15 and gtol 1e-10.
- The tight tolerances matter. Under DP the objective contains a large constant (‖noise‖²/2 ≈ 10⁴-10⁵), and without noise the default relative tolerance stopped B = 4 clip-only at MSE 4e-3.
- Inits, in order: the ratio init (B = 1 only), the public class mean, then uniform-random restarts.
- The restart with the lowest objective wins. Truth is never used by the optimiser.

**Metrics.**
- Per-image MSE after label-constrained Hungarian alignment, and PSNR = 10·log10(1/MSE), capped at 120 dB.
- The fraction of images whose reconstruction beats the public-mean template.
- Utility: accuracy of θ_t on the 200 public calibration images.

## Sanity checks (validation, public originals, debug only)
- **σ formula:** σ = (2C/B)·√(10/(2ρ)), with ρ = (√(L+ε) − √L)² and L = log(1/δ). It reproduces `sigma_per_step` in all 9 DP files. Summing the per-step zCDP costs and converting with ε = ρ + 2√(ρL) gives back ε_total exactly.
  - ρ_total = 3.43 / 0.298 / 0.021 for ε = 16 / 4 / 1.
- **Noise model:** observed minus true clipped-average gradient has std 0 (≈1e-16) without noise, and std ≈ σ for every DP file. So noise is i.i.d. N(0, σ²) on the averaged gradient at every step.

## Tuning and freeze
- **Grid** (per B, on `validation/batchB_eps_4.npz`): factor ∈ {0.001, 0.01, 0.03, 0.1, 0.3, 1, 3, 10} × restarts ∈ {1, 3}, selected by mean aligned MSE.
- **Frozen** (`config.json`, written before `observations/` is read):

| B | factor | restarts | val ε4 MSE prior | plain | public mean |
|---|---|---|---|---|---|
| 1 | 10 | 1 | 0.04476 | 0.283 | 0.04474 |
| 2 | 10 | 1 | 0.04473 | 0.269 | 0.04474 |
| 4 | 0.3 | 1 | 0.04430 | 0.288 | 0.04474 |

MSE falls monotonically as the factor grows from 0 to about 0.3-1. Beyond that it sits on the public-mean value (`results/tuning.csv`). The ε16 and ε1 grids show the same shape. Validation never found a prior strength that beats the template by more than 0.0005 MSE. With 20 images per B, the B = 4 choice of 0.3 over 1-10 is within noise.

## Results: validation (MSE / PSNR dB; share of images beating the public mean)

| B | scenario | plain | prior | public mean | prior beats mean |
|---|---|---|---|---|---|
| 1 | non-private | 0 / 120 | 0 / 120 | 0.0447 / 13.78 | 100% |
| 1 | clip-only | 0 / 120 | 0 / 120 | 0.0447 / 13.78 | 100% |
| 1 | ε16 | 0.307 / 5.2 | 0.0447 / 13.79 | 0.0447 / 13.78 | 60% |
| 1 | ε4 | 0.283 / 5.6 | 0.0448 / 13.78 | 0.0447 / 13.78 | 30% |
| 1 | ε1 | 0.267 / 5.9 | 0.0448 / 13.78 | 0.0447 / 13.78 | 45% |
| 2 | non-private | ~1e-12 / 118.9 | same | 0.0447 / 13.78 | 100% |
| 2 | clip-only | ~1e-12 / 118.6 | same | 0.0447 / 13.78 | 100% |
| 2 | ε16 | 0.277 / 5.6 | 0.0447 / 13.78 | 0.0447 / 13.78 | 40% |
| 2 | ε4 | 0.269 / 5.8 | 0.0447 / 13.78 | 0.0447 / 13.78 | 55% |
| 2 | ε1 | 0.222 / 6.9 | 0.0447 / 13.78 | 0.0447 / 13.78 | 45% |
| 4 | non-private | ~1e-12 / 116.0 | same | 0.0447 / 13.78 | 100% |
| 4 | clip-only | ~1e-12 / 116.0 | same | 0.0447 / 13.78 | 100% |
| 4 | ε16 | 0.254 / 6.0 | 0.0453 / 13.68 | 0.0447 / 13.78 | 30% |
| 4 | ε4 | 0.288 / 5.5 | 0.0443 / 13.83 | 0.0447 / 13.78 | 65% |
| 4 | ε1 | 0.279 / 5.6 | 0.0446 / 13.78 | 0.0447 / 13.78 | 55% |

Figures: `results/figs/recon_{non_private,clip_only,eps16,eps4}.png` and `mse_by_scenario.png`.

**Reading the table.**
- **Without noise the attack is exact for all batch sizes.**
  - B = 1 needs no optimisation: the ratio init alone gives MSE ~1e-29.
  - B = 2 and B = 4 converge to objective ~1e-13 within 350-1600 L-BFGS iterations.
  - Ten steps × 650 observed coordinates overdetermine 64·B unknowns. A softmax layer leaks its input linearly through every row of ∂W.
- **Clipping alone gives no protection here.** The clip factor min(1, C/‖g_i‖) is a known function of the candidate, so it is modelled exactly. It only slows convergence a little.
- **DP noise removes the signal.**
  - Each clipped example contributes a gradient of norm ≤ 1/B to the average.
  - The noise has σ = 0.6-31 per coordinate per step, across 650 coordinates and 10 steps.
  - Plain matching fits the noise: pixels saturate at 0/1, and MSE is about 6× the template's.
  - The prior attack, tuned on validation, collapses onto the public mean. Its MSE differs from the template's by at most 0.0006, and its win rate of 30-65% is a coin flip on 20 images.
  - The digit-shaped outputs in `recon_eps*.png` are class templates, not identity recovery.
- **Batch size.**
  - Without noise, larger B costs only optimisation time: the attack resolves the batch up to label-permutation, which scoring forgives.
  - With noise, larger B gets a *smaller* σ (Δ = 2/B), but each example's share of the signal shrinks by the same 1/B, so the per-example SNR is unchanged.

## Convergence (`results/figs/convergence.png`, `results/convergence.csv`)
| case | iterations to converge |
|---|---|
| B = 1 non-private and clip-only | 0 (exact init) |
| B = 2 non-private | ~940 |
| B = 4 non-private | ~1600 |
| clip-only (B = 2 / 4) | 360 / 790 |
| prior attacks under DP | 60-170 (strongly convex near the mean) |
| plain under DP | 14-500 |

How each run ended:
- Noise-free runs reached an objective ≤ 2e-13, i.e. an exact gradient match.
- DP runs ended with the objective changing over their last 10 iterations by < 1e-11 (relative) for the prior attack and ≤ 2e-5 for plain matching. L-BFGS-B stopped on its own tolerance, not on the iteration cap.

## Investigation: endpoints only vs full trajectory (plain, `results/endpoint_vs_full.csv`)
| B | non-private (endpoint / full) | clip-only | ε4 |
|---|---|---|---|
| 1 | 0.0016 / 0 | 0.0003 / 0 | 0.266 / 0.283 |
| 2 | 0.0033 / 0 | 0.0003 / 0 | 0.244 / 0.269 |
| 4 | 0.0054 / 0 | 0.0015 / 0 | 0.257 / 0.288 |

- **Without noise:** the endpoint shortcut treats a sum of gradients at ten different states as one gradient at θ₀. This model mismatch costs accuracy, and the full trajectory removes it.
- **Under DP:** the endpoint version is slightly *less* bad, because averaging ten noisy steps cuts the noise by √10. Both are still about 6× worse than the template.
- A noise-aware full-trajectory attack, i.e. the prior attack, dominates both.

## Utility (calibration accuracy, θ₀ = 0.96; `results/figs/utility.png`)
| B | non-private θ₁₀ | clip-only | ε16 | ε4 | ε1 |
|---|---|---|---|---|---|
| 1 | 0.934 | 0.943 | 0.610 | 0.213 | 0.139 |
| 2 | 0.937 | 0.951 | 0.832 | 0.353 | 0.156 |
| 4 | 0.936 | 0.955 | 0.941 | 0.701 | 0.201 |

- The noise that stops reconstruction also wrecks the public model. Ten noisy steps with σ ≫ ‖signal‖ push accuracy from 0.96 to near chance at ε = 1.
- Larger B means smaller σ, so it hurts utility less.

## Hidden Test (ε = 4; mean ± std over seeds 42/43/44)
Frozen prior attack; there are no originals, so these are attacker-side diagnostics only.

| B | trials/seed | final objective | MSE(prediction, public mean) | acc θ₀ → θ₁₀ |
|---|---|---|---|---|
| 1 | 100 | 218 075 ± 317 | < 1e-5 | 0.96 → 0.223 ± 0.008 |
| 2 | 50 | 54 605 ± 128 | < 1e-5 | 0.96 → 0.394 ± 0.003 |
| 4 | 25 | 13 660 ± 33 | 0.00043 ± 0.00004 | 0.96 → 0.648 ± 0.015 |

- As on validation, the predictions are almost exactly the public class templates (`results/figs/test_predictions_b4.png`).
- We therefore expect Test MSE ≈ the public-mean baseline (≈ 0.045 on validation).
- The three seeds reuse the same 100 private images with fresh noise. They show how stable the attack is under noise; they are not independent datasets.
- Following the instructions, the seeds were attacked separately and never combined across trials or scenarios.

## Limitations and open directions
- **Small validation set.** There are 20 images per B, so factor selection among 0.3-10 is not statistically resolved; all of those values give template-level MSE.
- **Finite attack budget.** One attack family (Gaussian prior, L-BFGS, few restarts) failed to beat the template at ε ≤ 16. That does not prove reconstruction impossible. The guarantee is the (ε, δ) bound: at ε = 16 it is weak in theory, even though this attack gets nothing.
- **Stronger priors.** Learned generative priors, or nearest-neighbour search over public images, could exploit the faint signal at ε = 16 better.
- **Not tried here:**
  - inferred labels in place of known ones;
  - changing-step batches, which need subsampled-Gaussian accounting;
  - combining repeats, which would need extra privacy accounting and is forbidden by the assignment.

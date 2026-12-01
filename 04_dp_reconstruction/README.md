# Project 04: Image Reconstruction from Ten DP Parameter Updates

Recover the private images used in ten consecutive SGD updates of a softmax classifier, given every parameter state θ₀…θ₁₀, and measure how per-example clipping and differential privacy stop the attack.

**Attacks:** plain gradient matching, gradient matching with a public Gaussian image prior, and a public-mean baseline that ignores the updates.
**Headline result:** without noise the attack is exact for batch sizes 1, 2 and 4, and clipping alone gives no protection. Under DP (ε = 16, 4, 1) no attack beats the public class template: the tuned prior attack converges to the template (MSE ≈ 0.045), and plain matching is about 6× worse.

## Task

- Public softmax classifier θ₀ = (W ∈ ℝ¹⁰ˣ⁶⁴, b ∈ ℝ¹⁰) on 8×8 Digits. One private batch of B ∈ {1, 2, 4} images is reused for 10 SGD steps (lr 0.1).
- The attacker knows the labels, lr, clip norm C = 1, σ, and all 11 states.
- DP: per-example clipping, Gaussian noise with σ set so that ε_total covers all ten steps (zCDP composition, δ = 1e-5).
- Public data ([public.npz](public.npz)): 800 prior images and 200 calibration images.
- Validation (`validation/`): non-private, clip-only, ε = 16 / 4 / 1 × B, with public originals for tuning.
- Hidden Test (`observations/`): ε = 4 only, seeds 42/43/44. Submit one NPZ per file with key `images`, shape (trials, B, 64), values in [0, 1].

Full brief: [DP_STUDENT_10STEPS.txt](DP_STUDENT_10STEPS.txt) and [START_HERE.txt](START_HERE.txt). Test scenario: [scenario.json](scenario.json).

## Approach

- **Observed gradients:** g_t = (θ_t − θ_{t+1}) / lr for t = 0…9, each evaluated at a known state θ_t (not the endpoint difference, which is a sum of gradients at ten different states).
- **B = 1 closed form:** every row k of ∂W equals ∂b_k·x, so x is recovered exactly by least squares over all rows and steps; clipping scales both sides equally.
- **Objective:** J(X) = Σ_t ‖ĝ_t(X; θ_t) − g_t‖²/2 + factor·σ²·(class-conditional Gaussian prior penalty). `factor = 0` is plain matching; `factor = 1` is the exact Gaussian MAP.
- **Optimizer:** L-BFGS-B over pixels in [0, 1] with torch autograd (float64), tight tolerances, and restarts from the ratio init, the class mean, then random points.
- **Freeze:** `factor` and restarts tuned per B on `validation/batchB_eps_4.npz` and written to [config.json](config.json) before `observations/` is read (factor 10 / 10 / 0.3 for B = 1 / 2 / 4).
- **Metrics:** MSE after label-constrained Hungarian alignment, PSNR, share of images beating the public mean, and model utility on the calibration images.

| Validation MSE (B = 1) | non-private | clip-only | ε16 | ε4 | ε1 |
|---|---|---|---|---|---|
| plain | 0 | 0 | 0.307 | 0.283 | 0.267 |
| prior | 0 | 0 | 0.0447 | 0.0448 | 0.0448 |
| public mean | 0.0447 | 0.0447 | 0.0447 | 0.0447 | 0.0447 |

The noise that stops reconstruction also destroys utility: calibration accuracy falls from 0.96 to 0.21 (B = 1, ε = 4) and near chance at ε = 1.

## Contents

| Path | What it is |
|---|---|
| [solution.ipynb](solution.ipynb) | All code and outputs: σ check, attacks, tuning, validation, investigations, Test predictions (runs in about 3 min) |
| [report.md](report.md) | Write-up: derivation, sanity checks, results, convergence, endpoint-vs-trajectory study, utility, limitations |
| [config.json](config.json) | Frozen attack settings |
| `results/` | Validation, tuning, convergence, utility and Test diagnostic tables, and `figs/` |
| `predictions/seed{42,43,44}/batch{1,2,4}_eps_4.npz` | Hidden-Test submissions |
| `public.npz`, `validation/`, `observations/` | Supplied data |

## Running

Use the shared venv at the repo root, which includes PyTorch:

```bash
pip install -r ../requirements.txt
```

Then open `solution.ipynb` and run all cells from this folder.

## Limitations

- Only 20 validation images per B, so the choice among prior factors 0.3–10 is not statistically resolved.
- One attack family with a finite budget failed under DP; that does not prove reconstruction impossible. Stronger learned priors might exploit the faint signal at ε = 16.
- Inferred labels and changing-step batches were not tried. Combining trials or seeds is forbidden by the assignment and would need extra privacy accounting.

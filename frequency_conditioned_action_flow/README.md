# Frequency-Conditioned Action Flow Toy

This package is a deterministic, source-grounded exploration of **Frequency-Conditioned Flow Matching for VLA Models (FreqFM)** (arXiv:2609.10405). It asks a deliberately narrow question:

> When an action chunk contains large, smooth transport motion and small, fast insertion corrections, what changes when flow matching is moved into DCT coordinates and its source, objective, and bottleneck capacity are conditioned on the training action spectrum?

The checked experiment uses synthetic 32-step, 2-DoF action chunks. Each chunk combines a low-frequency transport profile with a low-energy, high-frequency correction window over the final 38% of the horizon. A fixed-random-feature conditional velocity field is fit by ridge regression, compressed in fitted-response space, and integrated with a 12-step Euler solver.

This is **not** a FreqFM reproduction. There is no VLA, vision/language encoder, transformer action expert, LeRobot training, learned adaptive log scales, classifier-free guidance, LIBERO, VLA-Arena, AgiBot A2, or real robot. The spectral-conditioning surrogate explicitly allocates one shared rank budget across low/mid/high DCT bands.

## Primary source and claims checked

- Haochen Niu, Shengye Dong, Hao Liu, Peiwen Lin, and Wang Chuang, **“Frequency-Conditioned Flow Matching for VLA Models,”** arXiv:2609.10405, submitted September 9, 2026: <https://arxiv.org/abs/2609.10405>
- PDF inspected for the method equations and controlled-study descriptions: <https://arxiv.org/pdf/2609.10405>

The paper’s method has three spectrum-conditioned stages:

1. **DCT coordinates:** apply an orthonormal DCT-II along the action horizon.
2. **Spectrum-matched source:** estimate per-frequency/per-action-dimension power `P[k,d]` and sample source coefficients with variance `P[k,d]`, rather than using a frequency-flat white source.
3. **PSD-normalized objective and spectral guidance:** temper coefficient losses by `(P + epsilon)^rho` (the paper uses `rho=0.25`) and constrain classifier-free-guidance residuals in frequency-normalized transport units.

The paper reports that its paired temporal-flow baselines improve by `+0.7/+1.2` percentage points on LIBERO, `+5.5/+9.3` on LIBERO-Plus, and `+2.6/+4.2` on VLA-Arena for the two evaluated backbones. It also reports larger real-robot gains on stages requiring fine terminal alignment. Those are **source results**, not measurements from this toy.

## Compared methods

All methods use the same contexts, action chunks, random feature map, rank budget, ridge penalty, ODE solver, and paired random draws where mathematically applicable.

- `time_domain_baseline`: temporal flow matching with a standard white Gaussian source and global fitted-response rank compression.
- `plain_dct`: the same model in orthonormal DCT coordinates, still with a white source and raw loss.
- `dct_matched_source`: plain DCT plus a source whose coefficient variance matches the empirical action spectrum.
- `dct_psd_balanced`: matched source plus the paper’s tempered PSD normalization with `rho=0.25`.
- `frequency_balanced_conditioned`: matched source and PSD normalization, plus an explicit rank allocation of `6/3/3` to low/mid/high frequency bands under the same total rank budget of 12. This banded bottleneck is the toy’s frequency-conditioning surrogate.

The toy omits spectral transport-budgeted CFG because it does not train a conditional/unconditional neural pair. Its path-spectrum metric directly tests the source-matching claim instead.

## Why plain DCT is intentionally tied with time-domain flow

An orthonormal DCT is a change of coordinates, not automatically a better model. The time and plain-DCT rows use paired white sources and corresponding state projections. Their predictions agree to `8.37e-14` maximum absolute error. This sanity check prevents attributing a gain to the basis alone. In this toy, improvements require using frequency statistics to change the source and finite-capacity objective.

## Run

Use the repository’s established scientific Python environment:

```bash
cd /home/andypark/Projects/repos/vla-ideas
/home/andypark/Projects/repos/dhb-xr/.pixi/envs/default/bin/python \
  frequency_conditioned_action_flow/run_frequency_conditioned_action_flow.py
```

Smoke test without overwriting checked outputs:

```bash
rm -rf /tmp/frequency-conditioned-action-flow-smoke
/home/andypark/Projects/repos/dhb-xr/.pixi/envs/default/bin/python \
  frequency_conditioned_action_flow/run_frequency_conditioned_action_flow.py \
  --smoke --output-dir /tmp/frequency-conditioned-action-flow-smoke
```

Verify the generated package:

```bash
/home/andypark/Projects/repos/dhb-xr/.pixi/envs/default/bin/python \
  frequency_conditioned_action_flow/verify_package.py
```

Render the PDF report with the repository’s shared LaTeX helper (local `pdflatex` or Docker fallback):

```bash
./frequency_conditioned_action_flow/docs/render_pdf.sh
```

## Checked results

Default condition: 900 training chunks, 360 held-out chunks, 3 flow samples per training action, 3 inference sources averaged per test context, 12 Euler steps, and rank budget 12.

| Method | Success | Overall RMSE | Insertion RMSE | High-band RMSE | Endpoint error | Path spectrum distortion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Time-domain baseline | 0.0% | 0.532 | 0.5368 | 0.5269 | 0.3253 | 1.782 |
| Plain DCT | 0.0% | 0.532 | 0.5368 | 0.5269 | 0.3253 | 1.782 |
| DCT + matched source | **74.2%** | **0.0573** | **0.0671** | 0.04053 | **0.0623** | 0.000 |
| DCT + PSD-balanced loss | 73.9% | 0.0573 | 0.0671 | **0.04050** | 0.0625 | 0.000 |
| Frequency-balanced + conditioned | 66.7% | 0.0597 | 0.0705 | 0.04109 | 0.0677 | 0.000 |

Success requires both insertion-window RMSE `< 0.10` and terminal correction error `< 0.08`.

![Method comparison](outputs/method_comparison.png)

![Frequency diagnostics](outputs/frequency_diagnostics.png)

![Representative action chunk](outputs/representative_action_chunk.png)

## Interpretation

- The training action spectrum spans **3.85 decades**, so raw low-frequency energy can dominate a finite-capacity objective.
- Plain DCT is numerically equivalent to the paired time-domain baseline here. A basis change alone does not solve the white-source spectral mismatch.
- Spectrum matching reduces mean reference-path spectrum-shape distortion from `1.782` log10 units to numerical zero and changes held-out insertion RMSE from `0.5368` to `0.0671`.
- PSD normalization is effectively neutral in this fitted-response-compression toy: it changes high-band RMSE from `0.04053` to `0.04050`, while insertion RMSE and thresholded success remain nearly unchanged.
- The explicit `6/3/3` band allocation is a negative result. It worsens insertion RMSE to `0.0705` and success to `66.7%`; versus matched source alone, the paired success delta is `-7.5 ± 2.0` percentage points (normal 95% interval `[-11.5, -3.5]`).
- Under context perturbation `std=0.14`, matched source and PSD balancing remain close (`45.8%` and `46.1%` success), while the band-conditioned surrogate reaches `41.4%`. The local evidence supports matched source scaling, not the hand-selected band bottleneck.

![Context robustness](outputs/context_robustness.png)

![Path spectrum distortion](outputs/path_spectrum_distortion.png)

## Configured ablations

`outputs/ablations.csv` compares every row with the most elaborate toy configuration; it should not be read as a monotonic component ladder:

- Removing the hand-selected band allocation improves success by `7.2` points and slightly improves continuous error.
- Removing PSD balancing as well gives the best point estimate: matched source alone reaches `74.2%` success.
- Removing matched source causes the dominant failure: plain DCT returns to `0%` success in this deliberately scale-mismatched setup.
- Removing the DCT too makes no further difference because the paired orthonormal parameterization is equivalent.

## Relation to neighboring tracks

- `bspline_action_parameterization` studies compact continuous trajectory parameterization; this package instead changes the generative source and loss geometry of fixed action chunks.
- `streaming_action_denoising` studies scheduling and causal refinement across chunks; this package holds execution timing fixed and isolates within-chunk frequency statistics.
- `contact_consequence_prediction` models force outcomes during contact; this package contains no force signal and uses high-frequency terminal motion only as a spectral stress case.

## Outputs

- `outputs/trial_metrics.csv`: 7,200 per-sample rows (`5 methods × 4 context-noise levels × 360 tests`).
- `outputs/summary_metrics.csv`: mean and standard error for all method/noise cells.
- `outputs/ablations.csv`: default-condition mechanism removals relative to the full toy variant.
- `outputs/path_spectrum.csv`: spectral-shape distortion along the analytical flow reference path.
- `outputs/source_spread.csv`: prediction spread across inference sources.
- `outputs/metrics.json`: configuration, method definitions, command, headline metrics, paired uncertainty, and claim boundaries.
- `outputs/sanity_checks.json`: orthogonality, DCT round-trip, representation equivalence, finite-metric, and direction-of-effect checks.
- `outputs/*.png`: five generated figures.
- `docs/frequency_conditioned_action_flow_report.tex`: source-grounded LaTeX report.
- `docs/frequency_conditioned_action_flow_report.pdf`: rendered report.

## Limitations

- Fixed random features plus ridge fitting and fitted-response low-rank compression are not a neural flow model; the rank allocation is an explicit diagnostic bottleneck.
- The standard white source is intentionally left at unit coefficient variance, while the synthetic action spectrum is highly concentrated. This makes the source mismatch easy to observe and exaggerates its downstream effect.
- Averaging three generated trajectories estimates a conditional mean and hides multimodality.
- The synthetic correction carrier is known to the data generator; no contact dynamics, force sensing, perception error, or closed-loop replanning is simulated.
- PSD normalization is implemented as fixed tempered output scaling, not jointly learned per-coefficient log-variance weights.
- STB-CFG is omitted, so this package does not test the paper’s guidance projection.
- One seed, fixed band boundaries, the default `6/3/3` allocation, and toy-specific success thresholds are a configured demonstration rather than a broad hyperparameter conclusion; continuous errors and paired trial rows are the primary evidence.

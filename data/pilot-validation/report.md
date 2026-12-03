# Respyra pilot validation report

27 November 2026 · Exploratory results from two existing recordings · [Prospective protocol](../../preregistration/respyra-h10-validation.md) · [AsPredicted draft](../../preregistration/aspredicted.md) · [Critical literature review](../../background-literature/polar-validation-evidence.md)

## Recommendation

- **Waveform.** If a previous recording is available for training, start with ridge regression on the three signed, calibration-aligned projections. It had the smallest held-out error among the tested H10-only methods in both transfer directions, although the visual cue alone scored better. For a calibration-only baseline to run on a fresh session, keep the detrended PCA approach. The 20-second detrending sensitivity is worth including in development because it reduced waveform error relative to the 200-second `ChestDT` baseline in both recordings.
- **Phase.** Start with the causal slope of the detrended PCA waveform as the Polar-only transfer benchmark. Nonlinear phase classification performed better when trained on earlier trials from the same recording, and failed to transfer reliably. A phase estimator that depends on supervised per-session training needs a separate deployment claim and benchmark.
- **Hold.** The pilot establishes only a belt-plateau comparison, with poor transfer. Use simultaneous airflow and intentional short holds in the new cohort to validate the hold state.

The strongest within-task waveform in a follow-up comparison used **the visual cue plus Polar projections**. That is a plausible Respyra-specific aid if cue access is part of the intended use. Its performance cannot be interpreted as Polar-only sensing. The recorded targets were all 6 breaths/min; they give limited evidence about how the algorithms respond to unexpected rate changes or spontaneous breathing.

## 1. Reconstructed live feedback

The archived replay contained 172,773 target-frame rows across 72 trials. These scores compare gain-applied, clipped traces at a shared reconstructed time. Each trial receives equal weight. Undefined Pearson correlations are omitted only from the correlation summary, with 67 of 72 trial correlations defined for `ChestDT`. RMSE, bias and coverage still include constant output trials.

| Replayed output | Mean trial Pearson r | Mean trial CCC | RMSE (display spans) |
| --- | ---: | ---: | ---: |
| `ChestPCA` | 0.329 | 0.044 | 0.541 |
| `ChestDT` | 0.484 | 0.311 | 0.339 |

The large difference between r and CCC indicates that shape and level agreement diverged. For example, at gain 1.5 in the second recording the `ChestPCA` correlations were undefined across the 12 trials while error remained visible. `ChestDT` reduced error in all six recording-by-gain strata. The first pilot's 1.0-gain `ChestDT` had mean trial r 0.651 and the second pilot 0.292. This is a software replay of feedback, with approximate calibration selection and inferred packet timing. Hardware latency and actual displayed frames require prospective measurement. [Per-trial display results](frame-waveform.csv) · [Gain summaries](frame-gain-summary.csv)

## 2. Which accelerometer features reproduced the raw belt waveform?

The model comparison uses the original acceleration and force exports, with trial boundaries and target timing from Respyra markers. It uses a 10 Hz grid, a held latest available packet, and initial-calibration normalization of the belt. The reference is unclipped. Predictor features use contemporaneous or earlier samples. No tracking-trial offset or gain is fit on evaluation data. Forward evaluation trains on trials 1–12, 1–20 and 1–28 and tests the next eight, respectively. The two transfer runs each train on one entire recording and test only the other. Initial range calibration in the evaluation recording is allowed. The recordings are the unit of transfer here, with participant independence unverified.

| Model | Forward RMSE | Transfer RMSE | Transfer r | Transfer CCC |
| --- | ---: | ---: | ---: | ---: |
| Visual cue only | 0.143 | 0.172 | 0.915 | 0.781 |
| Constant training mean | 0.284 | 0.286 | — | 0.000 |
| Calibration-only `ChestDT` | 0.472 | 0.550 | 0.455 | 0.296 |
| Projection-only ridge | 0.246 | **0.254** | 0.443 | 0.306 |
| Projection and history ridge | 0.200 | 0.381 | 0.177 | 0.128 |
| All-feature ridge | **0.199** | 2.842 | −0.232 | −0.002 |
| All-feature boosted trees | 0.202 | 0.340 | 0.060 | 0.029 |
| Model chosen by inner training folds | 0.203 | 2.025 | −0.320 | −0.056 |

RMSE uses normalized display spans; lower is better. Means first average trials within each recording and then weight the two recordings equally. The forward column evaluates the last 24 trials in each recording. Projection-only transfer RMSE was 0.260 and 0.248 in the two directions. The baseline `ChestDT` still had slightly higher transfer correlation. Its lower CCC and higher RMSE show why optimizing r alone would select a different recommendation. The held-out error of richer models is genuine extrapolation beyond the calibration range, so those predictions were left visible. [Model scores](model-scores.csv) · [Recording-specific scores](recording-scores.csv)

History was the most informative addition for **within-recording** linear prediction. Omitting it from the full ridge raised forward RMSE from 0.199 to 0.238. Dropping individual feature families did not repair the transfer problem. Raw axis levels and orientation in particular carried poorly between recordings. The errors of the inner-selected method show that trial-level tuning on one recording cannot stand in for training and selecting against several held-out people. This is a feature-family ablation under correlated inputs; it does not establish that individual columns are causal or dispensable.

### Follow-up checks added after the first run

| Transfer model | Test recording 1 RMSE | Test recording 2 RMSE | Mean transfer CCC |
| --- | ---: | ---: | ---: |
| Visual cue only, fixed regularization | 0.195 | 0.149 | 0.781 |
| Visual cue plus Polar projection features | **0.180** | **0.128** | 0.827 |
| Calibration-only 20-second detrended PCA | 0.312 | 0.334 | 0.403 |
| Three projections mapped during 15-second calibration by ridge | 0.435 | 0.279 | 0.358 |

The cue-plus-Polar model reduced waveform RMSE in both directions against the identically tuned cue-only model. Its correlation was slightly lower in each case, and this improvement is an exploratory observation under one fixed pacing rate. The shorter detrending test gives a plausible low-complexity comparator with better agreement than the default `ChestDT`, at about 0.323 mean RMSE given these two files. It still had more error than projection-only transfer regression. All 72 targets had median cycle duration 10.0 seconds (6 breaths/min), with measured peak-to-peak intervals from 9.9 to 10.1 seconds. [Refinement scores](refinement-scores.csv) · [Target-rate audit](target-rates.csv)

## 3. Inhale-like, exhale-like and stationary phases

The evaluation grid contains 28,816 reference-valid tracking instants. A centered 0.2-second Gaussian smoother on the retrospective belt reference and a calibration-derived slope threshold defined 10,527 expansion samples and 11,614 contraction samples. Sustained low-slope runs of at least 0.8 seconds gave 3,161 belt-plateau samples. Another 3,514 samples were indeterminate, principally near reversals. A prospective physiological claim requires independently labeled airflow. Results below are per-trial averages and distinguish unknown predictions from reference-indeterminate frames.

| Model | Forward directional F1 | Transfer directional F1 | Transfer 3-class F1 | Transfer plateau F1 |
| --- | ---: | ---: | ---: | ---: |
| Visual cue only | 0.867 | 0.873 | 0.646 | 0.271 |
| `ChestPCA` trailing-slope rule | 0.562 | 0.535 | 0.374 | 0.097 |
| `ChestDT` trailing-slope rule | 0.575 | **0.552** | 0.379 | 0.081 |
| Projection and history logistic model | 0.715 | 0.415 | 0.268 | 0.038 |
| All-feature logistic model | 0.724 | 0.494 | 0.305 | 0.000 |
| All-feature boosted trees | **0.795** | 0.415 | 0.261 | 0.016 |

Directional F1 uses true expansion and contraction frames, counting unknown or plateau outputs as misses. Three-class F1 additionally includes the reference-defined plateaus. `ChestDT` directional F1 was 0.735 in the first transfer direction and 0.368 in the second. Its mean phase output coverage was 0.752; missing classes differ from the available waveform coverage of 1.000 under the replay freshness rule. This supports keeping an unknown state. Omitting history from the full logistic model lowered forward directional F1 from 0.724 to 0.586, with no evidence of robust transfer. The 20-second `ChestDT` refinement gave transfer directional F1 of 0.706 and 0.400, essentially the same two-recording mean as the original 200-second rule. The cue-plus-Polar phase refinement did not consistently improve on cue-only direction and reduced three-class performance in both transfer directions. [Phase support](phase-label-support.csv) · [Confusion counts](phase-confusion.csv)

## What to lock for the prospective study

1. Keep simple calibrated 200 s `ChestDT` as the comparison baseline, and register the signed multi-timescale projection model and shorter detrending option as Stage D candidates. Start with ridge for waveform fidelity. Test direct logistic and bounded nonlinear phase models against the causal slope rule using whole-participant splits.
2. Instrument data availability and use the actual time at which predictions were emitted. Include unshifted waveform agreement and time/coverage for phase predictions. Record spontaneous breathing and multiple target rates so cue predictability can be measured separately. Use airflow-verified hold labels and count missing Polar outputs.
3. Keep the two prior files and this entire analysis in development provenance. Use a distinct new validation cohort, with models and cutoffs frozen in advance. Current evidence shows a measurable H10 signal and some added waveform information beyond the cue, with large transfer uncertainty.

See the [comparison figure](method-comparison.png) for the two transfer outcomes and the first trial of each recording on a common waveform scale. The [run manifest](analysis-run.json) records the Python environment, checked replay input, script hashes and selection by fold. Reproduce the analysis with `uv run analysis/validate_pilot_breathing.py` from the repository root. This report and all pilot outputs remain in the project's local data directory.

## Tilt-only follow-up · 30 November 2026

Signed tilt projects the smoothed acceleration direction into a calibration-defined breathing plane through the estimated gravity vector. A second version subtracts the trailing 20-second circular mean of that angle. Each estimate uses its own calibration polarity and scale. All 72 pilot trials use the same waveform and phase scoring rules as the calibration-only ChestDT methods. [Tilt analysis](../../analysis/validate_pilot_tilt.py) · [Recording and summary scores](tilt-sensitivity.csv)

| Calibration-only method | Waveform RMSE | Expansion/contraction macro-F1 |
| --- | ---: | ---: |
| Fixed-reference signed tilt | 1.395 | 0.537 |
| Signed tilt with 20 s drift removal | 0.328 | 0.538 |
| 20 s ChestDT | 0.323 | 0.553 |
| 200 s ChestDT | 0.550 | 0.552 |

The 20-second tilt and ChestDT variants were close. Tilt was slightly better for waveform RMSE in the first recording (0.310 versus 0.312) and worse in the second (0.346 versus 0.334). ChestDT is the simpler baseline to retain for waveform and phase. Tilt normalization reduces sensitivity to magnitude changes that preserve direction, while sideways acceleration and whole-body tilt can still change the observed direction. Compare both methods at matched usable coverage in the prospective motion challenge. A synchronized torso-reference IMU would provide an independent measurement of gross movement if resistance to movement is a primary aim. [Limits of gravity-based inclination](https://www.analog.com/en/resources/app-notes/an-1057.html) · [Multi-IMU respiration comparator](https://link.springer.com/article/10.1007/s13239-023-00657-3)

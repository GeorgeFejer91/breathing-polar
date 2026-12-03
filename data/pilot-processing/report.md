# Real-time Polar H10 respiration filters

30 November 2026 · Exploratory Respyra pilot analysis

## Recommended filters

**With only the brief paired calibration, use a short multichannel FIR for the
Vernier-like waveform.** The 0.5 s ridge FIR had the best combination of error,
shape and performance after selecting settings on the other recording. The
0.8 s version had the highest correlation and concordance of the Polar-only
filters. Signed tilt plus a 0.065–0.22 Hz Butterworth bandpass had lower RMSE,
with weaker agreement on shape and amplitude.

**With earlier paired trials in the same session, use a 3 s multichannel ridge
FIR for the waveform and a separate 5 s logistic FIR for direction.** These
filters gave the strongest later-trial results. The same fitted settings gave
RMSE 0.351, Pearson r 0.093 and binary F1 0.533 when the learned coefficients
were applied to the other recording. A new session should get its own paired
calibration until the transfer failure is understood in prospective data.

| Use case and filter | RMSE ↓ | Pearson r ↑ | Concordance ↑ | Macro-F1 ↑ | Balanced accuracy ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cross-recording, short calibration, 0.5 s ridge FIR | 0.234 | 0.572 | 0.492 | — | — |
| Cross-recording, short calibration, 0.8 s ridge FIR | 0.237 | 0.591 | 0.495 | — | — |
| Cross-recording, short calibration, signed tilt + bandpass | 0.232 | 0.520 | 0.389 | — | — |
| Cross-recording, short calibration, 0.3 s ridge FIR + 1.5 s slope | — | — | — | 0.736 | 0.738 |
| Cross-recording, existing ChestDT-20s, 0.8 s slope for direction | 0.323 | 0.453 | 0.403 | 0.661 | 0.663 |
| Same recording, 3 s waveform ridge FIR | 0.163 | 0.836 | 0.737 | — | — |
| Same recording, 5 s phase logistic FIR | — | — | — | 0.883 | 0.883 |

All tabulated filters had full scored-sample coverage in these two recordings.
The recorded paced cue alone scored RMSE 0.149 and direction macro-F1 0.941
on the 72 trials. The Polar-only 0.10 Hz demodulator reached RMSE 0.229 with
concordance 0.349. Its concordance was 0.695 in recording 1 and 0.004 in
recording 2. Low error can coexist with an attenuated or poorly phased waveform.

Across recordings, the 0.5 s FIR scored RMSE 0.271 and 0.198, respectively.
The short-calibration phase winner scored F1 0.783 and 0.690. Selecting the
phase setting using the other recording substantially reduced performance.
The best inner-selected family reached F1 0.633. The apparent 0.736 phase
result is a candidate for replication. Within recording, inner-selected
trained filters scored RMSE 0.164 and F1 0.879 on later trials.

## Filter recipes

Start with the latest available Polar packet and a 0.18 s exponential smoother
applied in acquisition sample order. Read the latest smoothed vector at 10 Hz.
Use the marked paired calibration to establish the signed chest PCA axis, mean
gravity direction, perpendicular direction, and Vernier calibration scale.
The approximately 15 s paired segment is the only target data used to fit the
short-calibration candidates. Each FIR is a weighted linear combination of
current and previous feature readings. Its intercept and standardization are
fitted with the same calibration or training data as its weights.

The four scalar features are the chest projection with a trailing 20 s mean
removed, the chest projection after a causal 0.04–0.45 Hz Butterworth bandpass,
signed tilt with a 4 s exponential trend removed, and the original 20 s ChestDT
projection from sample-level processing. For the 0.5 s waveform FIR, take these
features at 0 and 0.5 s history and fit ridge regression with alpha 100 after
standardizing features. For shape, use the same features at 0, 0.4 and 0.8 s,
with the same alpha. For binary phase, use the same features at 0, 0.2 and
0.3 s, with alpha 10. Direction comes from the sign of the current estimate
minus its value 1.5 s earlier. A positive difference means belt expansion.

With earlier paired trials available, append the three 20 s detrended axes in
the calibration frame to the four scalar features. Use lags 0, 0.5, 1, 1.5, 2
and 3 s with ridge alpha equal to 0.01 times the waveform training sample count.
For phase, use lags 0, 0.5, 1, 2, 3, 4 and 5 s with class-balanced logistic
regression and inverse regularization `C = 1 / (0.01 × directional training
sample count)`. The history windows look backward from the current output time.
Observed hardware latency and phase-transition timing still require measurement.

## Evaluation and limits

The two runs evaluated causal baselines, tilt, magnitude, Butterworth and moving
baseline filters, rolling and recursive tangent PCA, slope compensation,
amplitude normalization, quadrature demodulation and short or trial-trained
FIRs. The final grid gave 1,392 outcome-specific recipes and 167,040 trial-score
rows, including baseline and task-rate sensitivities. Multiple recipes share
features, filter outputs or decision rules. The rankings are descriptive.

Transfer used all 36 trials in each held-out recording, with the marked paired
calibration still available. It scored 28,816 waveform samples and 22,141
directional samples. Forward evaluation used 24 later trials per
recording, with fits using only trials 1–12, 1–20 or 1–28. Within each family,
the additional inner-selection results choose settings on the final third of
outer-training trials. Trial scores were averaged within each recording and
then equally across recordings. RMSE is in units of the Vernier calibration
span. Pearson r describes shape similarity. Concordance also measures agreement
in offset and scale. Binary phase used reference-labeled belt expansion and
contraction and excluded ambiguous and plateau samples. The scored Vernier
reference labels were constructed retrospectively from the belt derivative.

The supplied Schipper paper motivates tracking a breathing direction under
posture and sensor changes. The rolling and gravity-constrained variants in
this benchmark implement simpler adaptive projections. Neither family led the
two pilot rankings. The supplied Respiro preprint gives an independent example
of challenges during movement and evaluates rate against spirometry. [Schipper
et al.](https://pubmed.ncbi.nlm.nih.gov/33739305/) · [Reidy et
al.](https://arxiv.org/abs/2411.08898v1)

Both recordings used the same 6 breaths/min pacing and unverified participant
distinctness. The Vernier signal measures belt tension. The strongest results
support choosing filters for a new validation study, which should vary pace,
breath depth, posture and strap placement, with airflow for physiological phase
and measured device-to-output timing. These pilots cannot establish reliability
during motion, clinical phase accuracy, or generalization to a new wearer.

## Reproduction

From the repository root, run `uv run analysis/benchmark_polar_processing.py`.
The `candidate-scores.csv` table contains all pooled rankings and metrics.
`recording-scores.csv` contains the per-recording breakdown.
`inner-selected-family-scores.csv` reports held-out selected family results.
`trial-scores.csv` contains the underlying scores and split assignments.
`waveform-examples.png` shows the first trial of the final forward block in
both recordings, using the waveform candidate with the highest calibration-only
transfer concordance and the strongest forward FIR. The individual traces use
the shared 10 Hz grid, without post-hoc shifts or amplitude fits.

Three focused synthetic tests passed. Changing all post-calibration belt
labels and future Polar features in both recordings preserved 372 filter and
feature prefixes. An independent CSV check reconciled trial counts, split
assignments, coverage and the headline scores.

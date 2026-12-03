# Real-time binary phase and transition check

The [phone detector](https://lynphan.github.io/Mobile-Phone-Breathing-Detection/)
uses 0.2 s and 200 s rolling averages at nominal 60 Hz, absolute axis
differences, a changing threshold, and timing rules to count breaths. The
Respyra ChestDT-200s baseline uses the same nominal windows and keeps the
sign via a calibrated chest-axis projection. The comparison below adapts
the thresholding idea to phase changes using the stronger short-calibration
FIR. No phone-specific thresholds were imported.

| All 72 tracking trials | Sample macro-F1 | Transition F1 within ±1 s | Emitted switches |
| --- | ---: | ---: | ---: |
| ChestDT-200s, signed 0.8 s slope | 0.649 | 0.421 | 2,100 |
| ChestDT-20s, signed 0.8 s slope | 0.661 | 0.428 | 1,990 |
| Short-calibrated FIR, signed 1.5 s slope | 0.736 | 0.429 | 2,025 |
| Same FIR with a deadband | 0.735 | 0.535 | 1,017 |
| Same FIR requiring two consecutive samples in the new direction | 0.735 | 0.485 | 1,499 |
| Same FIR with both rules | 0.723 | 0.545 | 926 |

The deadband retained the preceding phase until the slope crossed a threshold
of 10% of the calibration's 90th percentile absolute slope. The slope uses
the current and 1.5 s earlier waveform estimates. Calibration was the only
source for threshold scaling. The combined version also required two
consecutive samples beyond threshold. Mean signed offset among matched
transitions was +0.022 s for the plain FIR, +0.181 s for the deadband and
+0.262 s for both rules. These means describe different sets of matched events
and use belt-label transition times on an inferred packet timeline.

On the common 48 forward trials, the short-calibration slope scored 0.773
sample macro-F1 and 0.438 transition F1. The session-fitted direct logistic
filter scored 0.883 and 0.565. Its weights fit on earlier trials give sample
macro-F1 0.533 when moved across recordings in the earlier benchmark.

A reference switch is the first directional Vernier label after the opposite
label, with at most 2.5 s between directional samples. There were 698 such
switches in the 72 trials. Predicted switches are adjacent directional state
changes. Same-direction switches are matched chronologically one to one
within ±1 s. Per-sample F1 averages trials within recordings and then
recordings. Transition F1 pools events within each recording and then averages
the recording F1 scores equally. Switch counts are pooled across recordings.
This is a descriptive check on the same slow-paced pilots and belt-derived
labels. An external airflow reference and actual output timestamps are
needed to assess live physiological phase onsets.

Run `uv run --with numpy==2.4.6 --with scipy==1.17.1 --with scikit-learn==1.8.0 --with matplotlib==3.10.8 python data/pilot-processing/phase_followup.py` from the repository root. The private script checks the event matching and debounce on synthetic sequences before writing `phase-followup-scores.csv`.

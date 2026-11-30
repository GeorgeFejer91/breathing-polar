# Polar-only waveform and binary phase benchmark

Use the two recorded pilots to compare signal-processing candidates on the same
10 Hz reconstruction of the Polar packet timeline and Vernier belt signal.
Allow the marked initial paired calibration. Use only current and past Polar
measurements after calibration. Keep the paced target as an explicitly separate
comparator.

- Score the waveform with trial RMSE relative to the Vernier calibration span.
  Report Pearson correlation, concordance, signed bias and coverage alongside it.
- Score expansion versus contraction with macro-F1 and balanced accuracy on
  reference-labeled directional samples. Report coverage and count missing
  directional predictions as errors. Exclude belt plateaus and ambiguous samples.
- Compare calibrated projections, tilt, gravity magnitude, rolling PCA, drift
  removal, bandpass, linear filters and quadrature demodulation. Keep methods
  centered on the known 6 breaths/min task rate as a sensitivity analysis.
- Evaluate transfer in both directions between recordings and forward within
  each recording on trials 13–20, 21–28 and 29–36 after fitting on earlier trials.
  Rank candidates descriptively on common held-out trials. Separately select
  settings within each family by validating on the final third of training
  trials and evaluate that selection on the outer fold. Aggregate trials within
  each recording then average the two recording means equally.
- After the first run, refine the leading filter families with additional
  band edges, calibration FIR blends and slope windows, and extend the trained
  tap history to five seconds. Include a gravity-constrained recursive PCA
  variant inspired by the supplied Schipper paper. Treat the entire second pass
  as exploratory reuse of the pilots.
- Verify causal paths by changing future inputs and checking the unchanged
  prefix. Verify scoring, window boundaries, source isolation and output coverage.
- Keep participant-derived outputs under ignored `data/`. The study did not
  vary its pacing rate, establish unique participants, measure airflow or log
  physical sensor latency. The benchmark is exploratory and supports a candidate
  freeze for a prospective sample.

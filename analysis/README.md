# Reconstructed pilot feedback dataset

The two Respyra pilot recordings predate the [MPI live comparison patch](../experiment/mpi-feedback-comparison.patch). This offline replay estimates the three feedback channels the patch would have produced during their tracking trials. It uses the four relevant streams and clock offsets from the local [XDF CSV exports](convert_xdf_to_csv.py).

From the repository root, regenerate the CSV and its provenance manifest with:

```powershell
uv run analysis/reconstruct_pilot_feedback.py
```

The outputs are `data/reconstructed-feedback/pilot-feedback-reconstructed.csv` and `data/reconstructed-feedback/reconstruction.json`. Both are in the repository's Git-ignored data directory. The CSV has one row per recorded target emission within a tracking interval. Rows carry an explicit `pilot_offline_reconstruction` label and recording IDs that identify files. The manifest gives per-recording frame counts, calibration diagnostics, and SHA-256 checksums for the CSV and patch.

| Columns | Meaning |
| --- | --- |
| `recording_id`, `trial_number`, `condition`, `feedback_gain`, `tracking_frame_index` | Recording, trial marker context, visual gain, and within-trial row index |
| `recording_time_s`, `trial_time_s` | Corrected target timestamp relative to session start and tracking start |
| `target_force_n`, `vernier_force_n` | Recorded target force and most recent available belt sample in newtons |
| `vernier_sample_age_s`, `polar_packet_age_s` | Difference between the frame and the belt sample or inferred Polar packet end used in the replay |
| `vernier_feedback` | Belt trace height after the recorded gain and calibration-based display scaling |
| `polar_chest_pca_feedback` | Polar trace height from the causal 0.18 s exponential smoother projected onto the calibration PCA axis |
| `polar_chest_dt_feedback` | Polar trace height from the trailing 0.2 s mean minus the trailing 200 s mean, using the same PCA axis |

The three feedback values represent fractions of the display range, from 0 to 1. Both Polar traces use the belt calibration to choose polarity, their own percentile display ranges, and the recorded trial gain. `NaN` represents an unavailable value. The Polar replay applies a one-second freshness cutoff to inferred packet ends. The Vernier trace holds its latest sample as the live loop does, and the sample-age column makes stale values visible for analysis.

## Reconstruction choices

- Fit a linear correction from each stream's recorded LSL clock offsets. Use the target emission near the start of each tracking loop as its time anchor. The live comparison timestamps come after the display flip. The pilot files preserve neither those flip timestamps nor the inlet arrival times.
- Apply the Polar filters in stored sample order. The recorded timestamps overlap at packet boundaries. Both pilots support 36-sample groups with regular within-packet spacing and increasing end times. Use each group's last timestamp as its availability estimate, and use only earlier or simultaneous packets when evaluating a frame. Initialize the filters at the start of the recorded Polar stream.
- Reconstruct the active calibration interval from the marked phase. The phase includes operator prompts. Test 15-second windows starting at belt samples and retain those whose percentile-derived center and scaled amplitude match the accepted marker at its recorded precision. Use the middle candidate, taking the earlier middle one for an even count. The exact interval is ambiguous. Use one Polar snapshot per belt sample within that window as an approximation of the live calibration pairs.

Use this dataset to design the analysis, exercise the import and scoring workflow, and document pilot processing in the preregistration. It contains both existing pilot recordings. Confirmatory validation and hardware-to-display timing estimates require separately recorded data. No model was fit to the tracking trials to construct these channels.

## Exploratory waveform and phase validation

The [pilot comparison plan](pilot-validation-plan.md) describes a separate analysis that trains and compares causal estimators in forward trial blocks and across the two recordings. The final run also includes a labeled exploratory refinement using shorter detrending and a cue-plus-Polar comparison. Regenerate the local model tables, phase confusion counts, plots and run manifest from the raw exports and replay with `uv run analysis/validate_pilot_breathing.py`. The outputs and the pilot report are under `data/pilot-validation/`. The [prospective protocol](../preregistration/respyra-h10-validation.md) uses different participants and independent airflow reference labels for physiological phase.

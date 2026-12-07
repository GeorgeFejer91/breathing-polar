# Respyra pilot data

- [Breathing trial replay](https://georgefejer91.github.io/breathing-polar/)
- [Breathing Live playground](https://georgefejer91.github.io/breathing-polar/#breathing-live-playground)
- [Pilot data inventory](https://georgefejer91.github.io/breathing-polar/data/)
- [Pilot data inventory CSV](docs/pilot-data.csv)
- [Pilot recordings, CSV exports, and analysis data](data/README.md)
- [Reconstructed pilot feedback dataset](analysis/README.md)
- [Prospective Polar H10 validation protocol](preregistration/respyra-h10-validation.md)
- [AsPredicted form draft](preregistration/aspredicted.md)
- [Background literature on Polar H10 and respiratory sensing](background-literature/README.md)

## MPI live breathing recording

The [George with Codex patch](experiment/mpi-feedback-comparison.patch) applies
to the original `MPI-main(2).zip` experiment source. Run both commands from the
root of that source tree and substitute the path to this repository.

```sh
git apply --check --ignore-space-change "/path/to/breathing-polar/experiment/mpi-feedback-comparison.patch"
git apply --ignore-space-change "/path/to/breathing-polar/experiment/mpi-feedback-comparison.patch"
```

The launcher records `respyra_feedback_comparison` by default. It assigns each
tracking frame one LSL timestamp for all three normalized trace heights.

- `vernier_feedback` is the endpoint drawn on the participant's trace.
- `polar_chest_pca_feedback` is the live feedback estimate from Polar `ChestPCA`.
- `polar_chest_dt_feedback` is the live feedback estimate from Polar `ChestDT`.

The Polar estimates use the accepted calibration interval, the same trial gain,
and the data available when the frame is prepared. Polar values are `NaN` when
the signal is unavailable or uncalibrated. Each timestamp is taken after the
software's frame flip. Physical Bluetooth latency requires a hardware run.

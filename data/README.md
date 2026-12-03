# Respyra pilot dataset

- [Original XDF recordings](source/) include acceleration, ECG, belt force, target, markers, and LSL metadata for the two pilot runs.
- [Original acceleration CSVs](source/acceleration-csv/) contain 751,788 acceleration samples across the two runs.
- [Converted XDF streams](xdf-csv/) include per-stream CSVs, clock offsets, and metadata for each recording.
- [Waveform reference CSV](waveform-reference.csv) is the complete unified export. With Git LFS installed, run `git lfs pull` from the repository root to fetch the full file.
- [Analysis and reconstruction notes](../analysis/README.md) describe the derived CSVs, reports, replay files, and how to reproduce them.

The two runs are pilot data. The derived analyses are exploratory. See the [pilot inventory](https://georgefejer91.github.io/breathing-polar/data/) for counts by stream.

# Verification and readiness gates

Evidence must match the claim. Missing dependencies, credentials, hardware, or
runtime access produce `BLOCKED` or `NOT RUN`, never `VERIFIED`.

## Result vocabulary

- `VERIFIED`: the named check directly observed the claimed surface and passed.
- `PARTIAL`: some required evidence passed and the missing scope is named.
- `BLOCKED`: a concrete external or authority blocker prevented the check.
- `NOT RUN`: the check was intentionally not applicable or not attempted, with
  the reason stated.

## Gate 0: bootstrap readiness

From the repository root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File for-ai/scripts/check-context.ps1 -ProjectRoot . -RequireRemote
git status --short
git rev-parse HEAD
git ls-remote origin refs/heads/main
```

Pass when the context checker succeeds, the intended tree is clean, and local
`HEAD` equals `origin/main`.

## Gate 1: task contract

Before implementation, name:

- the observable user outcome;
- affected product surface and owner;
- acceptance criteria;
- focused check that can fail for the requested behavior;
- broader checks required by affected boundaries;
- explicitly deferred work.

## Gate 2: focused change

For the pilot inventory, count data rows from the two original CSV exports
using their header. For each XDF, use `mpi.recording.inspect_xdf` from the
Respyra 2.0 checkout to reconcile sample chunks with stream footers. Pool
counts by stream, then compare them with `docs/data/index.md` and
`docs/pilot-data.csv`. For dataset releases, verify the staged originals
against the source bytes and reconcile the per-stream exports, offsets, and
metadata. Check the unified CSV's Git LFS pointer against its byte count and
SHA-256, then fetch the object from GitHub after publication.

For the participant-feedback replay, run the focused waveform tests before
publishing any change to the candidate set, input handling, or projection.
The test checks the browser's selector registry and the scored waveform bank.
Remove the later accelerometer packets and substitute a different target and
post-calibration belt stream. Require identical estimates and availability
before the cutoff. Recheck new source recordings against the
[reconstruction protocol](RECONSTRUCTION.md) and compare the public projection
to the checked source rows.

```powershell
uv run --with numpy==2.4.6 --with scipy==1.17.1 --with scikit-learn==1.8.0 --with matplotlib==3.10.8 python -m unittest discover -s analysis -p test_export_waveform_reference.py
```

In the rendered replay, turn on Gain and Original Vernier feedback. Check
that selected Polar alternatives share the trial clock and display scale with
the original Vernier trace in the preview. Exercise deep, normal, and shallow
gain, and verify that the target dot shows the original feedback cue. Use
[the timing protocol](../preregistration/respyra-h10-validation.md#equipment-timing-and-recording)
before making a device-to-screen latency claim.

For changes to the candidate benchmark, run the full analysis test suite,
regenerate the aggregate score file, and check ranking, trial counts and data
provenance. Confirm the live score table switches between recorded and
simulated trials, signal scales and ranking measures. Inspect the table at a
narrow width and verify its horizontal scroll and keyboard access.

For changes to winner plots, regenerate the catalog and both trace groups.
Verify every catalog method maps to its tested causal output and that the
legacy replay still reads. In Chrome, plot every leader for both pilots and
the paired average across matched trials. Check gain, clearing, and dropout
handling against the payloads. On startup, confirm Vernier and the three
highest-ranked Polar traces plot from the first reserved repetition.
Confirm the harmonic group is fetched and both ranked groups load on demand.
Check that the numbered settings start with the 24-trial Vernier correlation
ranking before gain and that the group starting at rank 7 opens on selection.
Change Trials, Signal scale, and Sort table by. Check that the table's Replay
rank continues to match the measured Vernier marker order and selected
markers keep their waveforms. Clear the traces, select a lower-ranked
trace, then select All. Check that the leaderboard returns to signed Vernier
correlation order on the 24 reserved trials before gain, and that the
selected trace, Vernier, and the top three Polar traces are plotted.
Verify Show all configurations in the 70-trial
view retains the same marker numbers for its 16 selectable waveforms. Open
a fixed-scale row from the default table and confirm its waveform appears in
normal replay. Check that the three harmonic variants render in both plots. Verify
null traces in the initial setup trial of each pilot and in their paired
average when either pilot is in setup.

For changes to published metrics or their documentation, check each current
benchmark configuration and replay marker against the
[public metric explanation contract](PROJECT.md#public-metric-explanations).
Verify the three labeled parts, exact settings and reference roles against
the implementation. Resolve the linked sources and inspect the rendered
sections. Mark a release with a missing explanation or source as incomplete.

For Breathing Live playground changes, rebuild the browser bundle with
`python analysis/build_live_playground.py`. Run
`python -m unittest discover -s analysis -p test_live_playground.py`.
For Polar connection changes, run `node --test analysis/test_live_polar.mjs`.
Check that the page identifies the failed setup step, retries a dropped link
without reopening the picker, and reports readiness only after a live packet.
In idle feedback, check that real or fixture tilt changes the circle before
Start, a short packet gap holds the size, and a silent or dropped link recovers
without reopening the picker. Manual disconnect must cancel recovery.
For circle calibration, mark an exhale and inhale for reversed strap tilt in
Chrome, then verify the circle expands on inhale and keeps its direction
through automatic reconnection. For candidate shortcut changes, run
`node --test analysis/test_live_candidates.mjs` and check that keyboard
selection updates the candidate and clears incompatible filters.
For scenario changes, also run `node --test analysis/test_live_scenarios.mjs`.
In Chrome, use the leaderboard links, run a simulated mock trial through
completion, check the scores for the affected scenarios and inspect the narrow
layout. A simulated input or a mock Bluetooth characteristic verifies software
behavior. Record separately whether an actual H10 connected and streamed fresh
packets.

## Gate 3: integrated readiness

Run proportionate build, test, lint, type, runtime, visual, device, security,
and compatibility checks for every affected boundary. Do not run an expensive
or irrelevant full matrix for a documentation-only edit.

## Gate 4: publication

1. Review status and diff; preserve unrelated changes.
2. Confirm only intended paths are staged.
3. Confirm all required gates passed or are honestly reported.
4. Create one coherent commit under normal repository policy.
5. Push without force and without bypassing protection or secret scanning.
6. Confirm `origin/main` matches the pushed SHA and wait for the GitHub Pages
   workflow for that SHA to succeed.
7. Open the public site in a real browser after deployment. Confirm the
   changed pages and assets came from that SHA. Visually inspect screenshots
   or the rendered pages at desktop and narrow widths. For a change outside
   the site, inspect the live landing page as a smoke check.
8. Check the applicable UI rules in [SKILLS.md](SKILLS.md) on the live page.
   Check text reflow, clipping, overlap, contrast, keyboard focus, and the
   changed interactions when applicable. Record the deployment URL, pages,
   viewports, and observed results.

For [GitHub Pages](https://georgefejer91.github.io/breathing-polar/),
check that the source is `main:/docs` and the homepage loads the replay.
Check that the [pilot data inventory](https://georgefejer91.github.io/breathing-polar/data/)
matches the inventory CSV and that its download matches the committed bytes.
Headless browser screenshots are valid visual evidence when they have been
inspected.

## Handoff evidence

Report exact commands or observed surfaces, results, untested scope, commit SHA,
remote synchronization, CI/deployment state, and whether `for-ai/` changed.

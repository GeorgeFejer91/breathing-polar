# Polar breath playground

Open the [published playground](https://georgefejer91.github.io/respyra-publication/polar-playground/)
in desktop Chrome over HTTPS. Put on the Polar H10, connect it from the page,
and follow the 16-second calibration. If ACC start fails, close other apps
streaming from the strap and reconnect. Simulation starts with its own synthetic
calibration and can run the guided sequence again.

## Signal and radius

- The browser requests Polar Measurement Data acceleration at 200 Hz, ±8 g and
  16-bit resolution. It processes samples in packet order. The device timestamp
  orders packets. Browser arrival timestamps control circle presentation and
  packet freshness.
- Guided calibration estimates a signed movement vector from the endpoints of
  two inhale/exhale cycles. The 5th and 95th percentiles set the waveform range
  for each filter. The live detector has no pacing input after calibration.
- The fixed projection uses the most recent sample, with optional adjustable
  EMA smoothing. The two ChestDT choices subtract a trailing 20 or 200 s
  average from a 0.2 s average before projection. Longer averages fill as data
  arrive. Waveform mode maps calibrated displacement directly to radius.
- Phase mode uses either a trailing signed slope or the signed difference
  between short and long exponential averages. A deadband reduces switching
  from weak evidence. The optional stillness timer stops movement during
  sustained weak evidence. This state means still or uncertain.
- The phase circle advances linearly at the selected time to traverse its
  radius range. Inhale expands it, exhale contracts it, and stale data and
  large acceleration jumps stop it. The visible circle is clamped to 26–100%
  of its maximum physical radius. The metric and graph express progress
  through that range as 0–100%.

The phase radius follows the legacy Viscereality pattern of integrating a signed
rate over elapsed time, clamping to fixed bounds, and choosing the rate from
the requested duration of each phase. The signal modes use the same distinction
between continuous expansion and signed phase changes described in the
[Viscereality paper](https://www.hsbi.de/publikationsserver/download/6574/6575/muc-2025-mci-174.pdf).
The browser version uses new code for calibration and radius control.

## Timing and verification

Packet interval is a smoothed interval between browser notifications. Packet
age is the time since the last arrival. Packet-to-frame is the median of recent
notification-to-animation-callback measurements. Packet processing measures the
running average for the sample-processing loop. Those measurements use Chrome's
monotonic clock and omit sensor sampling, BLE transit and display scanout.
There is no deliberate playout buffer. The circle updates on the next animation
frame, independently of the lower-frequency chart and metrics updates.

These controls compare causal algorithms interactively. They do not estimate
airflow, verify voluntary holds, or reproduce the previously evaluated
Vernier-calibrated FIR weights. The page sends no sensor data to a server.

To run locally from the repository root:

```powershell
python -m http.server 8000 --directory docs --bind 127.0.0.1
node --test tests/polar-playground.test.mjs
```

Open `http://localhost:8000/polar-playground/`.

## Sources

- PMD framing and ACC settings adapted from the MIT-licensed
  [Polar-Stream browser client](https://github.com/GeorgeFejer91/Polar-Stream/blob/4631e727d4691a567d6e8d980245b87a099152ce/apps/polar-stream/ui/polar-web-bluetooth.js).
  Its notice is in `vendor/POLAR-STREAM-LICENSE`.
- Text measurement uses `@chenglou/pretext@0.0.9` from npm. Its entry imports and
  re-exports only `prepareWithSegments` and `measureLineStats`. The local ESM
  bundle was built with `esbuild@0.27.4 --bundle --format=esm --minify`, and the
  package notice is in `vendor/PRETEXT-LICENSE`.

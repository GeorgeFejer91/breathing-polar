# Project contract

## Purpose

Prepare a paper and publish cleared data from the breathing target-tracking
study conducted with [Respyra 2.0](https://github.com/GeorgeFejer91/respyra-2.0).

## Publication boundary

- Respyra 2.0 owns experiment code, acquisition, and recording contracts.
- This repository owns publication preparation. GitHub Pages serves `docs/`
  from `main`. The initial site contains the pilot data inventory and a CSV of
  pooled counts. Manuscript writing and scientific analyses are deferred.
- Original study files remain local until the scope of public release is
  confirmed. The current inventory contains pooled counts and generic stream
  labels. It omits recording names, device identifiers, timestamps, marker
  payloads, and participant-level samples.
- Approval to release data and the terms of any data license are separate
  decisions. The data license is **Undecided**.

## Active checklist

- [x] Read both XDF recordings and both acceleration CSV exports locally.
  The XDF chunk sample totals matched the recorded stream footers.
- [ ] Verify the deployed data-only inventory and CSV against the local totals.
- [ ] Resolve whether the source recordings or a reviewed export can be
  released publicly. Record the approved files and metadata scope.
- [ ] Prepare a manuscript when requested.

The overall publication goal remains open. The release scope for the source
files is pending. For the initial Pages deployment, see the live URL under
[verification](./VERIFICATION.md#gate-4-publication).

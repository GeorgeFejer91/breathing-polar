"""Verify the marked-rest adjustment against its two recorded Polar channels."""

import json

import numpy as np
from polar_packet_readout import MAX_AGE_S
from polar_rest_adjustment import capture_levels
from reconstruct_pilot_feedback import correct_clock


def verify_rest_gain(setup, setup_path, polar, peer, polar_clock, emitted, tolerance):
    """Replay logged decisions on the original inference clock, including disarmed periods."""
    adjustment = setup["adjustment"]
    gain = adjustment["gain"]
    initial = adjustment["first_rest"]
    gain_start, gain_stop = adjustment["gain_setup"]
    _, sample_proxy, receipt, inference = polar.T
    if not (
        np.isfinite([gain, initial["median"], gain_start, gain_stop]).all()
        and 0.5 <= gain <= 2
        and gain == adjustment["gain_fit"]["tail_slope"]
        and adjustment["pending_start_s"] is None
        and initial == adjustment["recent_rest"]
        and 9.9 <= initial["stop_s"] - initial["start_s"] <= 10.1
        and initial["stop_s"] <= gain_start
        and np.isclose(gain_stop - gain_start, 20, rtol=0, atol=1e-7)
        and np.isfinite(inference).all()
        and (np.diff(inference) > 0).all()
        and gain_stop <= inference[0]
    ):
        raise ValueError(
            "Invalid frozen rest and gain setup or recorded inference times"
        )
    # OSC gives no synchronized device time. Both embedded sample fields hold
    # the same local receipt clock. A disarmed adjustment can still have a
    # valid parent. A blank parent can retain the last (now stale) receipt.
    received = np.isfinite(receipt)
    parent_valid = np.isfinite(peer[:, 0])
    age = inference - receipt
    if (
        setup.get("max_age_s") != MAX_AGE_S
        or np.isinf(receipt).any()
        or not np.array_equal(sample_proxy, receipt, equal_nan=True)
        or np.any(np.diff(receipt[received]) < 0)
        or np.any(age[received] < 0)
        or np.any(parent_valid & (~received | (age > MAX_AGE_S)))
        or np.any(correct_clock(inference, polar_clock) > emitted + tolerance)
    ):
        raise ValueError("Invalid OSC receipt, packet age or inference-to-emission timing")
    name = setup_path.name.removesuffix(".setup.json") + ".rests.jsonl"
    if setup.get("rest_actions") != name:
        raise ValueError("The rest action log must match the Polar session")
    first = initial["median"]
    recent = np.full(len(peer), first, dtype=float)
    revisions = np.ones(len(peer), dtype=int)
    revision = 1
    pending = None
    change_times = []
    events = []
    last = gain_stop
    with setup_path.with_name(name).open(encoding="utf-8") as file:
        for line in file:
            action = json.loads(line)
            stamp, start, event = (
                action["inference_lsl_s"],
                action["start_s"],
                action["event"],
            )
            if not np.isfinite([stamp, start]).all() or stamp <= last:
                raise ValueError(
                    "Rest actions must follow the gain setup in chronological order"
                )
            i = np.searchsorted(inference, stamp)
            if inference[0] <= stamp <= inference[-1] and inference[i] != stamp:
                raise ValueError("Rest action has no matching recorded inference tick")
            if event == "started":
                if (
                    pending is not None
                    or start != stamp
                    or not np.isfinite(action["requested_lsl_s"])
                    or action["requested_lsl_s"] > stamp
                ):
                    raise ValueError("Invalid start of a marked rest")
                pending = start
                recent[i:] = np.nan
                revisions[i:] = 0
            elif event in ("rejected", "applied"):
                if pending != start or stamp < start + 10:
                    raise ValueError("Rest action does not finish its ten-second mark")
                pending = None
                if event == "applied":
                    rest = action["rest"]
                    if (
                        rest["start_s"] != start
                        or rest["stop_s"] != start + 10
                        or rest.get("observed_at_s", stamp) != stamp
                        or not np.isfinite(rest["median"])
                    ):
                        raise ValueError("Invalid applied rest capture")
                    # The whole marked interval is available when it lies inside the XDF.
                    if inference[0] <= start and stamp <= inference[-1]:
                        ix = (inference >= start) & (inference < rest["stop_s"])
                        ticks, values = capture_levels(
                            inference[ix],
                            peer[ix, 0],
                            start,
                            rest["stop_s"],
                            live_rest=True,
                        )
                        if (
                            np.searchsorted(inference, rest["stop_s"]) != i
                            or len(ticks) != rest["ticks"]
                            or np.median(values) != rest["median"]
                            or ticks[0] != rest["first_tick_s"]
                            or ticks[-1] != rest["last_tick_s"]
                            or np.max(np.diff(ticks)) != rest["max_tick_gap_s"]
                        ):
                            raise ValueError(
                                "Applied rest disagrees with its recorded Polar samples"
                            )
                    recent[i:] = rest["median"]
                    revision += 1
                    revisions[i:] = revision
            else:
                raise ValueError(f"Unknown rest action {event!r}")
            change_times.append(stamp)
            events.append(event)
            last = stamp
    expected = first + gain * (peer[:, 0] - recent)
    if not np.array_equal(expected, peer[:, 1], equal_nan=True):
        raise ValueError("Recorded rest-gain levels disagree with the marked captures")
    times = correct_clock(np.array(change_times), polar_clock)
    changed = np.r_[True, np.diff(revisions) != 0]
    return {
        "gain": gain,
        "first_rest_level": first,
        "actions": [
            {"event": event, "time_s": float(t)}
            for event, t in zip(events, times, strict=True)
        ],
        "adjusted_samples": int(np.isfinite(expected).sum()),
        "parent_samples": int(np.isfinite(peer[:, 0]).sum()),
    }, (emitted[changed], revisions[changed])

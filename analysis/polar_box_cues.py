"""Schedule paired box-breath cues from the time of the previous display swap."""

from dataclasses import dataclass

STREAM_NAME = "respyra_wearer_markers"
STREAM_TYPE = "WearerMarkers"
CHANNEL = "Marker"
BOX_PHASES = ("inhale", "high", "exhale", "low", "rest", "end")
BOX_PHASE_S = 4.0
BOX_REST_TAIL_S = 1.0
BOX_ORDERS = ("smaller-first", "larger-first")
PHASE_TEXT = {
    "high": "Hold",
    "exhale": "Exhale",
    "low": "Hold",
    "rest": "Breathe normally",
    "end": "Breathe normally",
}


@dataclass(frozen=True)
class BoxCue:
    text: str
    marker: str | None = None
    phase: str | None = None


class BoxPresentation:
    """Advance on swaps so delays never shorten the next cue."""

    def __init__(self, order):
        if order not in BOX_ORDERS:
            raise ValueError("Choose smaller-first or larger-first")
        self.order = (
            ("smaller", "larger") if order == "smaller-first" else ("larger", "smaller")
        )
        self.attempt = 0
        self.phase = None
        self.phase_started = None
        self.requested = False
        self.complete = False

    def request_start(self):
        if self.phase is None and self.attempt < len(self.order):
            self.requested = True

    def frame(self, now, *, ready):
        if self.complete:
            return BoxCue("Pair recorded")
        if self.phase is None:
            if self.attempt == len(self.order):
                return BoxCue("Pair recorded", "complete")
            if self.requested and ready:
                depth = self.order[self.attempt]
                return BoxCue(
                    f"Inhale · {depth} breath", f"present-box box-1 {depth}", "inhale"
                )
            return BoxCue("Breathe normally")

        duration = BOX_REST_TAIL_S if self.phase == "rest" else BOX_PHASE_S
        if now < self.phase_started + duration:
            if self.phase == "inhale":
                return BoxCue(f"Inhale · {self.order[self.attempt]} breath")
            return BoxCue(PHASE_TEXT[self.phase])
        phase = BOX_PHASES[BOX_PHASES.index(self.phase) + 1]
        return BoxCue(PHASE_TEXT[phase], f"box-phase {phase}", phase)

    def swapped(self, cue, stamp):
        if cue.marker == "complete":
            self.complete = True
        elif cue.phase == "end":
            self.phase = None
            self.attempt += 1
        elif cue.phase is not None:
            self.phase = cue.phase
            self.phase_started = stamp
            self.requested = False

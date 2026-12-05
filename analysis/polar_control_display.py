# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pylsl==1.18.2", "PySide6==6.11.1"]
# ///
"""Show the live Polar body level and log software display swaps on the LSL clock."""

import argparse
import csv
import json
import math
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from polar_box_cues import (
    BOX_ORDERS,
    CHANNEL,
    STREAM_NAME,
    STREAM_TYPE,
    BoxPresentation,
)
from polar_voluntary_tracker import OUTLET_LABELS, OUTLET_NAME

DISPLAY_STREAM = "respyra_polar_display"
DISPLAY_CHANNELS = ("display_level", "display_clipped", "polar_emitted_time_s")
WINDOW_HEIGHT = 680
METER_TOP = 0.20
METER_BOTTOM = 0.78
RULER_SPANS = 6


@dataclass(frozen=True)
class DisplayFrame:
    level: float | None = None
    raw: float | None = None
    emitted_at: float | None = None
    clipped: bool = False

    @property
    def compressed(self):
        return not self.clipped and self.level != self.raw


@dataclass(frozen=True)
class DisplayScale:
    lower: float
    upper: float
    max_age_s: float
    mapping: str = "clip"
    outer_margin_spans: float | None = None

    def __post_init__(self):
        if not (
            all(map(math.isfinite, (self.lower, self.upper, self.max_age_s)))
            and self.lower < 0
            and self.upper > 1
            and self.max_age_s > 0
        ):
            raise ValueError(
                "Choose finite display bounds below 0 and above 1, and a positive freshness limit"
            )
        if self.mapping not in ("clip", "compressed"):
            raise ValueError(f"Unknown display mapping: {self.mapping}")
        if self.outer_margin_spans is not None:
            if self.mapping != "compressed":
                raise ValueError("An outer margin requires compressed mapping")
            if not (
                math.isfinite(self.outer_margin_spans) and self.outer_margin_spans > 0
            ):
                raise ValueError("Choose a positive finite outer margin")
        low, high = self.viewport
        if not math.isfinite(high - low):
            raise ValueError("Display range exceeds the finite screen scale")

    @classmethod
    def from_metadata(cls, metadata):
        return cls(
            *metadata.get("linear_range", metadata["display_range"]),
            metadata["max_polar_age_s"],
            metadata.get("display_mapping", "clip"),
            metadata.get("outer_margin_spans"),
        )

    @property
    def margin(self):
        if self.outer_margin_spans is not None:
            return self.outer_margin_spans
        return (self.upper - self.lower) / 2

    @property
    def viewport(self):
        if self.mapping == "clip":
            return self.lower, self.upper
        margin = self.margin
        return self.lower - margin, self.upper + margin

    def fraction(self, level):
        low, high = self.viewport
        return (level - low) / (high - low)

    def shown_level(self, raw):
        """Dot displacement in the same units as the stationary setup guides."""
        if raw < self.lower:
            edge = self.lower
        elif raw > self.upper:
            edge = self.upper
        else:
            return raw
        if self.mapping == "clip":
            return edge
        margin = self.margin
        distance = abs(raw - edge)
        # Equivalent to m*d/(m+d), with unit slope at the join and no overflow.
        offset = (
            distance / (1 + distance / margin)
            if distance < margin
            else margin / (1 + margin / distance)
        )
        return edge + math.copysign(offset, raw - edge)

    def frame(self, level, emitted_at, draw_time):
        if not (math.isfinite(level) and 0 <= draw_time - emitted_at <= self.max_age_s):
            return DisplayFrame()
        displayed = self.shown_level(level)
        return DisplayFrame(
            displayed, level, emitted_at, self.mapping == "clip" and displayed != level
        )


def paint_raw_ruler(painter, chart, raw, dot_y, color):
    """Keep the original Polar level readable at the dot on a constant-gain ruler."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFontMetricsF, QPen

    painter.save()
    font = painter.font()
    font.setPixelSize(min(font.pixelSize(), max(12, int(chart.left() * 0.18))))
    painter.setFont(font)
    metrics = QFontMetricsF(font)
    label_height = metrics.height()
    spine = chart.left() - 9
    painter.setPen(QColor("#bbd9ed"))
    painter.drawText(
        QRectF(3, chart.top() - label_height - 4, chart.left() - 6, label_height),
        Qt.AlignmentFlag.AlignCenter,
        "Polar ruler",
    )
    painter.drawText(QPointF(chart.right() + 12, chart.top() - 7), "Setup guides")
    pixels_per_span = chart.height() / RULER_SPANS
    whole = math.floor(raw)
    fraction = raw - whole
    # Work in nearby quarters, even if the absolute level is very large.
    first = math.ceil(4 * (fraction + (dot_y - chart.bottom()) / pixels_per_span))
    last = math.floor(4 * (fraction + (dot_y - chart.top()) / pixels_per_span))
    ruler_pen = QPen(QColor("#bbd9ed"), 1.5)
    painter.setPen(ruler_pen)
    painter.drawLine(QPointF(spine, chart.top()), QPointF(spine, chart.bottom()))
    for quarter in range(first, last + 1):
        major = quarter % 4 == 0
        y = dot_y + (fraction - quarter / 4) * pixels_per_span
        painter.drawLine(QPointF(spine - (13 if major else 6), y), QPointF(spine, y))
        if (
            major
            and chart.top() + label_height / 2 <= y <= chart.bottom() - label_height / 2
        ):
            text = str(whole + quarter // 4)
            if metrics.horizontalAdvance(text) <= spine - 19:
                painter.drawText(
                    QRectF(2, y - label_height / 2, spine - 19, label_height),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    text,
                )
    painter.setPen(QPen(color, 1.5))
    painter.drawLine(QPointF(spine, dot_y), QPointF(chart.center().x(), dot_y))
    painter.restore()


def photodiode_is_bright(level):
    return level is not None and math.isfinite(level) and level >= 0.5


def fit_cue_text(font, text, width):
    from PySide6.QtGui import QFontMetricsF

    measured = QFontMetricsF(font).horizontalAdvance(text)
    if measured > width:
        font.setPixelSize(max(14, int(font.pixelSize() * width / measured)))
    return font


def paint_meter(
    window, scale, frame, *, photodiode_patch=False, cue=None, hint="Esc to finish"
):
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen

    w, h = window.width(), window.height()
    painter = QPainter(window)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.fillRect(QRectF(0, 0, w, h), QColor("#111918"))
    painter.setPen(QColor("#eaf3f0"))
    heading = QFont("Segoe UI")
    heading.setPixelSize(max(20, round(h * 0.042)))
    title = "Breathing feedback" if cue is None else cue.text
    if cue is not None:
        fit_cue_text(heading, title, w - 24)
    painter.setFont(heading)
    painter.drawText(
        QRectF(0, 0.04 * h, w, 0.10 * h),
        Qt.AlignmentFlag.AlignCenter,
        title,
    )
    top, bottom = h * METER_TOP, h * METER_BOTTOM
    left, right = w * 0.20, w * 0.72
    label = QFont("Segoe UI")
    label.setPixelSize(max(14, round(h * 0.033)))
    if photodiode_patch:
        # Reserve space for the label and the patch without moving the middle scan line.
        metrics = QFontMetricsF(label)
        label_width = max(
            metrics.horizontalAdvance(text) for text in ("Low", "Middle", "High")
        )
        right = min(right, w - 64 - label_width)
    chart = QRectF(left, top, right - left, bottom - top)
    painter.setPen(QPen(QColor("#829693"), 1.25))
    painter.drawRect(chart)
    painter.setFont(label)

    def y(level):
        return bottom - scale.fraction(level) * (bottom - top)

    for level, text in ((0.0, "Low"), (0.5, "Middle"), (1.0, "High")):
        line_y = y(level)
        painter.setPen(QPen(QColor("#a8b8b2"), 1.0, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(left, line_y), QPointF(right, line_y))
        painter.setPen(QColor("#eaf3f0"))
        painter.drawText(QPointF(right + 12, line_y + 5), text)

    if frame.level is not None:
        marker_color = QColor(
            "#ffc176" if frame.clipped or frame.compressed else "#7ae3c8"
        )
        if scale.mapping == "compressed":
            paint_raw_ruler(painter, chart, frame.raw, y(frame.level), marker_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(marker_color)
        radius = max(7, round(h * 0.019))
        painter.drawEllipse(QPointF((left + right) / 2, y(frame.level)), radius, radius)
        painter.setPen(marker_color)
        level_text = f"{frame.raw:.2f}" if abs(frame.raw) < 1e5 else f"{frame.raw:.3g}"
        if frame.clipped:
            limit = "Above" if frame.raw > frame.level else "Below"
            level_text = f"{limit} display range ({level_text})"
        elif frame.compressed:
            level_text = f"Polar {level_text} · reduced dot movement"
    else:
        painter.setPen(QColor("#eaf3f0"))
        level_text = "Signal unavailable"
    painter.drawText(
        QRectF(0, h * 0.84, w, 0.07 * h), Qt.AlignmentFlag.AlignCenter, level_text
    )
    painter.setPen(QColor("#b7c8c0"))
    if cue is not None:
        painter.setFont(fit_cue_text(QFont(label), hint, w - 24))
    painter.drawText(
        QRectF(0, h * 0.92, w, 0.06 * h), Qt.AlignmentFlag.AlignCenter, hint
    )
    if photodiode_patch:
        color = "#ffffff" if photodiode_is_bright(frame.level) else "#000000"
        painter.fillRect(QRectF(w - 48, y(0.5) - 20, 40, 40), QColor(color))
    painter.end()


def run_display(
    inlet,
    outlet,
    clock,
    writer,
    scale,
    *,
    duration=None,
    fullscreen=False,
    photodiode_patch=False,
    box=None,
    marker_outlet=None,
    marker_writer=None,
):
    from pylsl.util import LostError
    from PySide6.QtCore import QSize, Qt, QTimer
    from PySide6.QtGui import QGuiApplication, QSurfaceFormat
    from PySide6.QtOpenGL import QOpenGLWindow

    class FeedbackWindow(QOpenGLWindow):
        def __init__(self):
            super().__init__()
            self.latest_level = math.nan
            self.latest_time = math.nan
            self.painted_frame = None
            self.painted_cue = None
            self.logged_swaps = 0
            self.box_markers = 0
            self.box_ready = False
            self.write_failure = None
            self.frameSwapped.connect(self.log_swap)

        def keyPressEvent(self, event):
            if event.key() == Qt.Key.Key_Escape:
                self.close()
            elif box is not None and event.key() == Qt.Key.Key_Space:
                if self.box_ready and not event.isAutoRepeat():
                    box.request_start()
            else:
                super().keyPressEvent(event)

        def paintGL(self):
            try:
                samples, stamps = inlet.pull_chunk(timeout=0.0, max_samples=512)
            except LostError:
                samples, stamps = [], []
                self.latest_level = math.nan
                self.latest_time = math.nan
            if stamps:
                self.latest_level = samples[-1][0]
                self.latest_time = stamps[-1]
            drawn_at = clock()
            frame = scale.frame(self.latest_level, self.latest_time, drawn_at)
            cue, hint = None, "Esc to finish"
            if box is not None:
                self.box_ready = (
                    frame.level is not None
                    and marker_outlet.have_consumers()
                    and outlet.have_consumers()
                )
                cue = box.frame(drawn_at, ready=self.box_ready)
                if box.phase is None and box.attempt < len(box.order):
                    hint = (
                        "Space to begin · Esc to finish"
                        if self.box_ready
                        else "Waiting for feedback and LabRecorder"
                    )
            paint_meter(
                self,
                scale,
                frame,
                photodiode_patch=photodiode_patch,
                cue=cue,
                hint=hint,
            )
            self.painted_frame = frame
            self.painted_cue = cue

        def log_swap(self):
            frame, self.painted_frame = self.painted_frame, None
            cue, self.painted_cue = self.painted_cue, None
            if frame is None:
                return
            swapped_at = clock()
            missing = frame.level is None
            try:
                writer.writerow(
                    (
                        swapped_at,
                        "display",
                        "" if missing else frame.level,
                        "" if missing else int(frame.clipped),
                    )
                )
                outlet.push_sample(
                    [math.nan, math.nan, math.nan]
                    if missing
                    else [frame.level, int(frame.clipped), frame.emitted_at],
                    timestamp=swapped_at,
                )
                if cue is not None and cue.marker is not None:
                    self.box_markers += 1
                    payload = json.dumps(
                        {"sequence": self.box_markers, "command": cue.marker}
                    )
                    marker_writer.writerow((swapped_at, payload))
                    marker_outlet.push_sample([payload], timestamp=swapped_at)
                    box.swapped(cue, swapped_at)
            except (OSError, RuntimeError) as error:
                self.write_failure = error
                QGuiApplication.exit(1)
                return
            self.logged_swaps += 1

    fmt = QSurfaceFormat()
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QGuiApplication([])
    window = FeedbackWindow()
    window.setTitle("Respyra Polar feedback")
    window.setMinimumSize(QSize(420, 400))
    window.resize(760, WINDOW_HEIGHT)
    timer = QTimer(window)
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.timeout.connect(window.update)
    timer.start(16)
    if fullscreen:
        window.showFullScreen()
    else:
        window.show()
    if duration is not None:
        QTimer.singleShot(round(duration * 1000), window.close)
    result = app.exec()
    if window.write_failure is not None:
        raise RuntimeError("Display recording failed") from window.write_failure
    if not window.logged_swaps:
        raise RuntimeError("The display produced no recorded buffer swaps")
    if box is not None and not box.complete:
        raise RuntimeError("The box pair ended before both attempts were recorded")
    return result


def main(args, scale):
    import pylsl

    sidecar = args.csv.with_suffix(".display.json")
    box = BoxPresentation(args.box_order) if args.box_order else None
    marker_path = args.csv.with_name(f"{args.csv.stem}-markers.csv") if box else None
    paths = (args.csv, sidecar, marker_path) if box else (args.csv, sidecar)
    if any(path.exists() for path in paths):
        raise SystemExit(
            "Use a new display filename. Existing recordings are preserved."
        )
    prop, value = (
        ("source_id", args.source_id) if args.source_id else ("name", OUTLET_NAME)
    )
    sources = pylsl.resolve_byprop(prop, value, timeout=3.0)
    if (
        len(sources) != 1
        or sources[0].type() != "PolarControl"
        or sources[0].channel_count() != len(OUTLET_LABELS)
    ):
        raise SystemExit("Expected one respyra_polar_control stream for this session")
    source = sources[0]
    inlet = pylsl.StreamInlet(
        source, max_buflen=1, processing_flags=pylsl.proc_clocksync
    )
    inlet.open_stream(timeout=3.0)
    info = pylsl.StreamInfo(
        DISPLAY_STREAM,
        "PolarDisplay",
        len(DISPLAY_CHANNELS),
        0,
        pylsl.cf_double64,
        args.csv.stem,
    )
    channels = info.desc().append_child("channels")
    for label in DISPLAY_CHANNELS:
        channels.append_child("channel").append_child_value("label", label)
    outlet = pylsl.StreamOutlet(info)
    try:
        metadata = {
            "polar_source_id": source.source_id(),
            "display_range": list(scale.viewport),
            "linear_range": [scale.lower, scale.upper],
            "display_mapping": scale.mapping,
            "raw_ruler_spans": RULER_SPANS if scale.mapping == "compressed" else None,
            "max_polar_age_s": scale.max_age_s,
            "software_timing": "QOpenGLWindow.frameSwapped on the local LSL clock",
        }
        if scale.outer_margin_spans is not None:
            metadata["outer_margin_spans"] = scale.outer_margin_spans
        if args.photodiode_patch:
            metadata["photodiode_patch"] = True
        with ExitStack() as recordings:
            marker_outlet, marker_writer = None, None
            if box is not None:
                marker_info = pylsl.StreamInfo(
                    STREAM_NAME, STREAM_TYPE, 1, 0, pylsl.cf_string, marker_path.stem
                )
                marker_info.desc().append_child("channels").append_child(
                    "channel"
                ).append_child_value("label", CHANNEL)
                marker_outlet = pylsl.StreamOutlet(marker_info)
                marker_file = recordings.enter_context(
                    marker_path.open("x", encoding="utf-8", newline="", buffering=1)
                )
                marker_writer = csv.writer(marker_file)
                marker_writer.writerow(("lsl_timestamp_s", "marker"))
                metadata.update(
                    box_order=args.box_order, box_marker_source_id=marker_path.stem
                )
            file = recordings.enter_context(
                args.csv.open("x", encoding="utf-8", newline="", buffering=1)
            )
            writer = csv.writer(file)
            writer.writerow(("time_s", "source", "level", "clipped"))
            with sidecar.open("x", encoding="utf-8") as file:
                json.dump(metadata, file, indent=2)
            return run_display(
                inlet,
                outlet,
                pylsl.local_clock,
                writer,
                scale,
                duration=args.duration_s,
                fullscreen=args.fullscreen,
                photodiode_patch=args.photodiode_patch,
                box=box,
                marker_outlet=marker_outlet,
                marker_writer=marker_writer,
            )
    finally:
        inlet.close_stream()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--csv", required=True, type=Path, help="new display observation CSV"
    )
    cli.add_argument(
        "--source-id",
        help="tracker session source ID, which is the stem of its Polar CSV filename",
    )
    cli.add_argument(
        "--lower",
        type=float,
        default=-1.0,
        help="lower end of the linear display interval",
    )
    cli.add_argument(
        "--upper",
        type=float,
        default=2.0,
        help="upper end of the linear display interval",
    )
    cli.add_argument(
        "--mapping",
        choices=("compressed", "clip"),
        default="compressed",
        help="use fixed outer margins beyond the linear interval (default), or stop the dot at its ends",
    )
    cli.add_argument(
        "--outer-margin-spans",
        type=float,
        help="width of each compressed outer margin in setup spans (default: half the linear interval)",
    )
    cli.add_argument("--max-age-s", type=float, default=0.25)
    cli.add_argument("--duration-s", type=float)
    cli.add_argument("--fullscreen", action="store_true")
    cli.add_argument(
        "--box-order",
        choices=BOX_ORDERS,
        help="show and mark one pair of box breaths in this depth order",
    )
    cli.add_argument(
        "--photodiode-patch",
        action="store_true",
        help="enable the optical timing patch for a dedicated bench recording",
    )
    args = cli.parse_args()
    if args.duration_s is not None and (
        not math.isfinite(args.duration_s) or args.duration_s <= 0
    ):
        cli.error("--duration-s must be positive")
    try:
        scale = DisplayScale(
            args.lower,
            args.upper,
            args.max_age_s,
            args.mapping,
            args.outer_margin_spans,
        )
    except ValueError as error:
        cli.error(str(error))
    sys.exit(main(args, scale))

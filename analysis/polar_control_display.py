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
from dataclasses import dataclass
from pathlib import Path

from polar_voluntary_tracker import OUTLET_LABELS, OUTLET_NAME

DISPLAY_STREAM = "respyra_polar_display"
DISPLAY_CHANNELS = ("display_level", "display_clipped", "polar_emitted_time_s")


@dataclass(frozen=True)
class DisplayFrame:
    level: float | None = None
    raw: float | None = None
    emitted_at: float | None = None

    @property
    def clipped(self):
        return self.level is not None and self.level != self.raw


@dataclass(frozen=True)
class DisplayScale:
    lower: float
    upper: float
    max_age_s: float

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

    def fraction(self, level):
        return (level - self.lower) / (self.upper - self.lower)

    def frame(self, level, emitted_at, draw_time):
        if not (math.isfinite(level) and 0 <= draw_time - emitted_at <= self.max_age_s):
            return DisplayFrame()
        displayed = min(self.upper, max(self.lower, level))
        return DisplayFrame(displayed, level, emitted_at)


def paint_meter(window, scale, frame):
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QPainter, QPen

    w, h = window.width(), window.height()
    painter = QPainter(window)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.fillRect(QRectF(0, 0, w, h), QColor("#111918"))
    painter.setPen(QColor("#eaf3f0"))
    heading = QFont("Segoe UI")
    heading.setPixelSize(max(20, round(h * 0.042)))
    painter.setFont(heading)
    painter.drawText(
        QRectF(0, 0.04 * h, w, 0.10 * h),
        Qt.AlignmentFlag.AlignCenter,
        "Breathing feedback",
    )
    top, bottom = h * 0.20, h * 0.78
    left, right = w * 0.20, w * 0.72
    chart = QRectF(left, top, right - left, bottom - top)
    painter.setPen(QPen(QColor("#829693"), 1.25))
    painter.drawRect(chart)
    label = QFont("Segoe UI")
    label.setPixelSize(max(14, round(h * 0.033)))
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
        marker_color = QColor("#ffc176" if frame.clipped else "#7ae3c8")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(marker_color)
        radius = max(7, round(h * 0.019))
        painter.drawEllipse(QPointF((left + right) / 2, y(frame.level)), radius, radius)
        painter.setPen(marker_color)
        level_text = f"{frame.raw:.2f}"
        if frame.clipped:
            limit = "Above" if frame.raw > frame.level else "Below"
            level_text = f"{limit} display range ({level_text})"
    else:
        painter.setPen(QColor("#eaf3f0"))
        level_text = "Signal unavailable"
    painter.drawText(
        QRectF(0, h * 0.84, w, 0.07 * h), Qt.AlignmentFlag.AlignCenter, level_text
    )
    painter.setPen(QColor("#b7c8c0"))
    painter.drawText(
        QRectF(0, h * 0.92, w, 0.06 * h), Qt.AlignmentFlag.AlignCenter, "Esc to finish"
    )
    painter.end()


def run_display(
    inlet, outlet, clock, writer, scale, *, duration=None, fullscreen=False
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
            self.logged_swaps = 0
            self.write_failure = None
            self.frameSwapped.connect(self.log_swap)

        def keyPressEvent(self, event):
            if event.key() == Qt.Key.Key_Escape:
                self.close()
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
            frame = scale.frame(self.latest_level, self.latest_time, clock())
            paint_meter(self, scale, frame)
            self.painted_frame = frame

        def log_swap(self):
            frame, self.painted_frame = self.painted_frame, None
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
    window.resize(760, 680)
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
    return result


def main(args):
    import pylsl

    sidecar = args.csv.with_suffix(".display.json")
    if args.csv.exists() or sidecar.exists():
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
    scale = DisplayScale(args.lower, args.upper, args.max_age_s)
    try:
        metadata = {
            "polar_source_id": source.source_id(),
            "display_range": [scale.lower, scale.upper],
            "max_polar_age_s": scale.max_age_s,
            "software_timing": "QOpenGLWindow.frameSwapped on the local LSL clock",
        }
        with sidecar.open("x", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2)
        with args.csv.open("x", encoding="utf-8", newline="", buffering=1) as file:
            writer = csv.writer(file)
            writer.writerow(("time_s", "source", "level", "clipped"))
            return run_display(
                inlet,
                outlet,
                pylsl.local_clock,
                writer,
                scale,
                duration=args.duration_s,
                fullscreen=args.fullscreen,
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
    cli.add_argument("--lower", type=float, default=-1.0)
    cli.add_argument("--upper", type=float, default=2.0)
    cli.add_argument("--max-age-s", type=float, default=0.25)
    cli.add_argument("--duration-s", type=float)
    cli.add_argument("--fullscreen", action="store_true")
    args = cli.parse_args()
    if args.duration_s is not None and (
        not math.isfinite(args.duration_s) or args.duration_s <= 0
    ):
        cli.error("--duration-s must be positive")
    try:
        DisplayScale(args.lower, args.upper, args.max_age_s)
    except ValueError as error:
        cli.error(str(error))
    sys.exit(main(args))

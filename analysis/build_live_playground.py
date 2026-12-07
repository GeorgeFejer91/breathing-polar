"""Bundle the same estimator sources used by the local live tracker."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from live_playground import SUPPORTED, setup_plan


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "feedback_scores", "live_playground", "polar_gravity_correction", "polar_paced_tracker",
    "polar_pose_step", "polar_posture_correction", "polar_repeat_setup",
    "polar_rest_adjustment", "polar_setup_motion_screen", "polar_setup_profiles",
    "polar_setup_tempo", "polar_signal_processing",
    "polar_stage_centers", "polar_vibration",
)


def build():
    site = ROOT / "docs" / "replay" / "live"
    with ZipFile(site / "trackers.zip", "w") as archive:
        for module in SOURCES:
            name = f"{module}.py"
            source = (ROOT / "analysis" / name).read_text(encoding="utf-8")
            archive.writestr(ZipInfo(name), source, ZIP_DEFLATED)
    plans = {method: setup_plan(method) for method in sorted(SUPPORTED)}
    (site / "setup-plans.json").write_bytes(
        (json.dumps(plans, indent=None, separators=(",", ":")) + "\n").encode())


if __name__ == "__main__":
    build()

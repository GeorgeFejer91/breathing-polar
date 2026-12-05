"""Verify that scored feedback and blinded review came from the same recording."""

import hashlib
import math
import re
from contextlib import contextmanager


def sha256_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@contextmanager
def recording_fingerprint(path):
    """Keep the original fingerprint only if the file stays stable while reading."""
    before = path.stat()
    yield sha256_file(path)
    after = path.stat()
    if (after.st_mtime_ns, after.st_size) != (before.st_mtime_ns, before.st_size):
        raise ValueError(
            "The XDF changed while reading it. Stop recording before exporting"
        )


def verify_scoring_recording(samples, annotations, audit):
    review = annotations.get("recording", {})
    export = audit.get("recording", {})
    if not isinstance(review, dict) or not isinstance(export, dict):
        raise ValueError("Expected recording fingerprints from the review and export")
    xdf = export.get("xdf_sha256", "")
    if not isinstance(xdf, str) or re.fullmatch(r"[a-f0-9]{64}", xdf) is None:
        raise ValueError("The export audit needs a valid XDF fingerprint")
    if not review.get("xdf_sha256"):
        raise ValueError(
            "The annotations need a fingerprint from the blinded XDF review"
        )
    if review["xdf_sha256"] != xdf:
        raise ValueError("The review and export came from different XDF recordings")
    if export.get("samples_sha256") != sha256_file(samples):
        raise ValueError("The samples CSV differs from the verified export audit")
    reference = review.get("reference_sha256", "")
    if (
        not isinstance(reference, str)
        or re.fullmatch(r"[a-f0-9]{64}", reference) is None
    ):
        raise ValueError(
            "The annotations need a valid review reference CSV fingerprint"
        )
    marker = audit.get("vernier_reference_marker_id")
    if marker:
        high = audit.get("setup_windows_s", {}).get("high", ())
        if (
            not isinstance(high, (list, tuple))
            or len(high) != 2
            or not isinstance(high[1], (int, float))
            or not math.isfinite(high[1])
            or any(block["start_s"] <= high[1] for block in annotations["blocks"])
        ):
            raise ValueError(
                "Vernier reference marks must finish before the scored blocks"
            )
    return {
        "xdf_sha256": xdf,
        "samples_sha256": export["samples_sha256"],
        "reference_sha256": reference,
        "polar_source_id": export.get("polar_source_id"),
        "display_source_id": export.get("display_source_id"),
    }

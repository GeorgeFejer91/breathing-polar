import base64
import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from export_polar_acc_capture import export_raw_acc
from export_wearer_control import check_osc_receipts
from polar_acc_capture import RAW_ACC_LABELS, RAW_ACC_TYPE
from test_export_wearer_control import native_clock, xdf_chunk, xdf_stream
from test_polar_packet_readout import DEVICE_START_NS, PATH, encode, gravity


class ExportPolarAccCaptureTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.xdf = root / "session.xdf"
        self.setup = root / "session-polar.setup.json"
        self.destination = root / "raw-acc.csv"
        self.setup.write_text(
            json.dumps({"raw_osc_source_id": "raw-session", "axis_stream": PATH}),
            encoding="utf-8",
        )

    def fixture(self, *, sequence=(7, 8), wrong_address=False):
        self.rows = [gravity(0.1, 34), gravity(1.2, 38)]
        receipts = np.array([3.74, 3.74])
        endpoint = [DEVICE_START_NS + 1, DEVICE_START_NS + 190_000_001]
        payload = [
            [
                str(index),
                base64.b64encode(
                    encode(device_ns, xyz, "/other" if wrong_address else PATH)
                ).decode("ascii"),
            ]
            for index, device_ns, xyz in zip(sequence, endpoint, self.rows, strict=True)
        ]
        self.xdf.write_bytes(
            b"XDF:"
            + xdf_chunk(1, b"<info><version>1.0</version></info>")
            + xdf_stream(
                3,
                RAW_ACC_TYPE,
                "raw-session",
                RAW_ACC_LABELS,
                receipts,
                payload,
                strings=True,
            )
        )

    def test_round_trip_keeps_equal_receipt_times_order_and_integer_pmd_ticks(self):
        self.fixture()
        result = export_raw_acc(self.xdf, self.setup, self.destination, 0.005)
        self.assertEqual(result["sample_count"], 72)
        self.assertEqual(result["first_receive_sequence"], 7)
        self.assertEqual(result["last_receive_sequence"], 8)
        with self.destination.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(rows[0]["device_endpoint_ns"], str(DEVICE_START_NS + 1))
        self.assertEqual(
            rows[-1]["device_endpoint_ns"], str(DEVICE_START_NS + 190_000_001)
        )
        self.assertEqual(rows[0]["sample_index"], "0")
        self.assertEqual(rows[-1]["sample_index"], "37")
        self.assertEqual(float(rows[0]["receipt_lsl_s"]), native_clock(3.74, 3))
        np.testing.assert_allclose([float(r["receipt_recorder_s"]) for r in rows], 3.74)
        xyz = [[float(r[axis]) for axis in ("x_mg", "y_mg", "z_mg")] for r in rows]
        np.testing.assert_array_equal(xyz, np.vstack(self.rows).astype(np.float32))

    def test_missing_recorded_packet_and_wrong_address_do_not_export(self):
        for options, message in (
            ({"sequence": (7, 9)}, "receive sequence"),
            ({"wrong_address": True}, "OSC datagram"),
        ):
            with self.subTest(message=message):
                self.fixture(**options)
                with self.assertRaisesRegex(ValueError, message):
                    export_raw_acc(self.xdf, self.setup, self.destination, 0.005)
                self.assertFalse(self.destination.exists())

    def test_finite_feedback_receipts_must_exist_and_precede_inference(self):
        clock = [(0.0, -100.0), (100.0, -100.0)]
        polar = np.array([[0.7, 104.0, 104.0, 104.2], [np.nan, 104.0, 104.0, 104.5]])
        emitted = np.array([4.21, 4.51])
        self.assertEqual(
            check_osc_receipts(polar, clock, emitted, np.array([3.64, 4.0]), 0.005), 1
        )
        with self.assertRaisesRegex(ValueError, "missing from the raw"):
            check_osc_receipts(polar, clock, emitted, np.array([3.64, 4.1]), 0.005)
        polar[0, 3] = 103.99
        with self.assertRaisesRegex(ValueError, "receipt and inference"):
            check_osc_receipts(polar, clock, emitted, np.array([3.64, 4.0]), 0.005)


if __name__ == "__main__":
    unittest.main()

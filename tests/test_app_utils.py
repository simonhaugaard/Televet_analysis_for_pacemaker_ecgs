from __future__ import annotations

import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app_utils import run_uploaded_analysis, safe_stem


def synthetic_txt(duration_s: int = 90) -> bytes:
    rows = []
    elapsed = 0.0
    while elapsed < duration_s:
        rr = 1600
        elapsed += rr / 1000
        second = int(elapsed) % 86400
        hh, rem = divmod(second, 3600)
        mm, ss = divmod(rem, 60)
        rows.append(f"{rr} {hh:02d}:{mm:02d}:{ss:02d} 38 1 0")
    return ("\n".join(rows) + "\n").encode("ascii")


class AppUtilsTests(unittest.TestCase):
    def test_safe_stem(self):
        self.assertEqual(safe_stem("../../Horse A?.txt"), "Horse_A")

    def test_analysis_bundle(self):
        result = run_uploaded_analysis(synthetic_txt(), "horse.txt", {}, "Test horse")
        self.assertIn("summary", result)
        self.assertIn("archive", result)
        self.assertEqual(result["summary"]["RED_candidates"], 0)
        with zipfile.ZipFile(io.BytesIO(result["archive"])) as archive:
            names = set(archive.namelist())
        self.assertIn("episodes.csv", names)
        self.assertIn("screening_report.html", names)
        self.assertIn("run_metadata.json", names)

    def test_rejects_unsupported_upload(self):
        with self.assertRaises(ValueError):
            run_uploaded_analysis(b"data", "horse.exe", {})


if __name__ == "__main__":
    unittest.main()

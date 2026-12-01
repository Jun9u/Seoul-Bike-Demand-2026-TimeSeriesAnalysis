import csv
import hashlib
import io
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download
import preprocess
import validate
import usage_input


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "이용정보_2502.csv"
        self.month = pd.Period("2025-02", freq="M")
        self.header = "대여일자,대여시간,대여소번호,대여소명,이용건수\n"
        self.enterContext(patch.object(preprocess, "OUT", self.root / "data/processed"))
        self.enterContext(patch.object(validate, "ROOT", self.root))

    def write_rows(self, rows):
        self.path.write_text(self.header + "\n".join(rows) + "\n", encoding="cp949")

    def test_sparse_aggregation_and_independent_check(self):
        self.write_rows(["2025-02-01,3,00102,가,2", "2025-02-01,5,00102,가,0",
                         "2025-02-01,3,00102,가,3"])
        report = preprocess.aggregate(self.path, self.month, 1)
        self.assertEqual((report["total_rentals"], report["observed_station_hours"]), (5, 2))
        row = {"path": self.path, "period": "202502"}
        audit, stations, hours = validate.usage_file(row, self.path)
        self.assertEqual(audit["explicit_zero_rows"], 1)
        self.assertEqual(list(stations.index), ["102"])
        self.assertEqual(sorted(hours.hour), [3, 5])
        validate.check_parquet(row, stations, hours)
        with self.assertRaises(AssertionError):
            validate.check_parquet(row, stations + 1, hours)

    def test_bad_key_or_count_never_publishes(self):
        for line in ["2025-02-01,24,00102,가,1", "2025-02-01,0,00102,가,1.5",
                     "2025-01-31,0,00102,가,1", "2025-02-01,0,,가,1",
                     "2025-02-01,0,00102,가,-1"]:
            with self.subTest(line=line):
                self.write_rows([line])
                with self.assertRaises(ValueError):
                    preprocess.aggregate(self.path, self.month, 1)
                self.assertFalse((preprocess.OUT / "hourly/202502.parquet").exists())

    def test_normalization_collision_across_chunks(self):
        self.write_rows(["2025-02-01,0,00102,가,1", "2025-02-01,1,102,가,1"])
        with self.assertRaisesRegex(ValueError, "정규화 충돌"):
            preprocess.aggregate(self.path, self.month, 1)

    def test_invalid_name_bytes_preserve_rentals(self):
        self.path.write_bytes(self.header.encode("cp949") + b"2025-02-01,1,00102,\x98?,1\n")
        self.assertEqual(preprocess.aggregate(self.path, self.month, 3)["total_rentals"], 1)
        report, _, _ = validate.usage_file({"period": "202502"}, self.path)
        self.assertEqual(report["decode_error_cells"], '{"대여소명":1}')

    def test_known_quote_repair_leaves_original_unchanged(self):
        path = self.root / "서울특별시 공공자전거 이용정보(시간대별)_2312.csv"
        line = b'"2023-12-12","17","05752","name??,"1"\n'
        original = b'header\n' + line
        path.write_bytes(original)
        with (self.root / "sources.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["original_filename", "sha256"],
                                     [path.name, hashlib.sha256(original).hexdigest()]])
        with (self.root / "csv_repairs.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["line", "line_start", "line_sha256", "quote_position"],
                                     [2, 7, hashlib.sha256(line).hexdigest(), line.index(b'??,')+2]])
        with patch.object(usage_input, "METADATA", self.root):
            with usage_input.usage_input(path) as view:
                self.assertEqual(view.read_bytes(), original.replace(b'??,', b'??",'))
            self.assertEqual(path.read_bytes(), original)
            path.write_bytes(original + b"changed")
            with self.assertRaisesRegex(ValueError, "해시"):
                with usage_input.usage_input(path):
                    self.fail("changed source accepted")

    def test_monthly_unmatched_keys_and_missing_id(self):
        control = pd.DataFrame({"기준년월": ["202502"] * 3, "id": ["1", "3", None],
                                "대여건수": [8, 2, 1]})
        raw = pd.Series({"1": 7, "2": 5})
        report, detail = validate.reconcile("202502", raw, control,
                                            {"202412": {"1"}, "202506": {"1", "2"}})
        self.assertEqual(report["hourly_minus_monthly"], 1)
        self.assertEqual(report["monthly_no_id_rentals"], 1)
        self.assertEqual(report["matched_abs_difference"], 1)
        self.assertEqual(detail.difference.isna().sum(), 2)

    def test_fetch_checks_bytes_and_reuses_existing_file(self):
        data = b"one original file"
        row = {"relative_path": "data/raw/example.csv", "bytes": len(data),
               "sha256": hashlib.sha256(data).hexdigest(), "download_url": "https://example.test/file",
               "source_page": "https://example.test/", "method": "GET"}
        with patch.object(download, "ROOT", self.root), patch.object(download, "urlopen") as get:
            get.return_value = io.BytesIO(data)
            download.fetch(row)
            download.fetch(row)
            self.assertEqual(get.call_count, 1)
            path = self.root / row["relative_path"]
            path.write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                download.fetch(row)
            self.assertEqual(path.read_bytes(), b"damaged")
            self.assertEqual(get.call_count, 1)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Automated SQLite Data-Layer Unit-Test Suite (T1-T8, Paper 2 Table 13)
plus Bounded ROI Bitmap Cache verification.
"""
from __future__ import annotations

import csv
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from database_manager import DatabaseManager  # noqa: E402
from roi_bitmap_cache import BoundedROILabelCache  # noqa: E402


class TestSQLiteT1ToT8(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "test_metro.db"
        self.db = DatabaseManager(str(self.db_path))

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def test_T1_schema_and_index_init(self):
        cur = self.db.conn.cursor()
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertTrue({"tasks", "detection_records"}.issubset(tables))
        indexes = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        self.assertIn("idx_records_task", indexes)

    def test_T2_per_row_insert_and_readback(self):
        self.db.create_task("t2", "image", "demo", "YOLO11n", "best.pt", 0.35)
        for i in range(50):
            ok = self.db.insert_record("t2", i, "Scratch", 0.85, f"K1+{i}", (10, 20, 30, 40))
            self.assertTrue(ok)
        rows = self.db.get_records_by_task("t2", limit=100)
        self.assertEqual(len(rows), 50)

    def test_T3_single_transaction_batch_insert(self):
        self.db.create_task("t3", "video", "demo.mp4", "YOLOv10n", "best.pt", 0.35)
        batch = [
            {"frame_index": i, "defect_type": "Damage", "confidence": 0.91, "mileage": f"K2+{i}", "bbox": (1, 2, 3, 4)}
            for i in range(500)
        ]
        n = self.db.insert_records("t3", batch)
        self.assertEqual(n, 500)
        rows = self.db.get_records_by_task("t3", limit=600)
        self.assertEqual(len(rows), 500)

    def test_T4_indexed_task_query_limit_sorted(self):
        self.db.create_task("t4", "video", "demo.mp4", "YOLOv10n", "best.pt", 0.35)
        batch = [{"frame_index": i, "defect_type": "Dent", "confidence": 0.77, "mileage": f"K3+{i}", "bbox": (0, 0, 10, 10)} for i in range(1131)]
        self.db.insert_records("t4", batch)
        rows = self.db.get_records_by_task("t4", limit=1000)
        self.assertEqual(len(rows), 1000)
        self.assertEqual(rows[0]["frame_index"], 1130)

    def test_T5_ledger_csv_export_12_columns(self):
        self.db.create_task("t5", "video", "demo.mp4", "YOLOv10n", "best.pt", 0.35)
        batch = [{"frame_index": i, "defect_type": "Gap", "confidence": 0.88, "mileage": f"K4+{i}", "bbox": (5, 5, 20, 20)} for i in range(300)]
        self.db.insert_records("t5", batch)
        csv_path = Path(self.tmp.name) / "ledger.csv"
        self.assertTrue(self.db.export_records_to_csv("t5", str(csv_path)))
        with open(csv_path, encoding="utf-8-sig") as f:
            reader = list(csv.reader(f))
        self.assertEqual(len(reader), 301)  # header + 300 rows
        self.assertEqual(len(reader[0]), 12)

    def test_T6_task_status_update(self):
        self.db.create_task("t6", "video", "demo.mp4", "YOLOv10n", "best.pt", 0.35)
        self.db.update_task_status("t6", "finished")
        row = self.db.conn.execute("SELECT status, finished_at FROM tasks WHERE task_id='t6'").fetchone()
        self.assertEqual(row["status"], "finished")
        self.assertIsNotNone(row["finished_at"])

    def test_T7_cascading_delete_zero_orphans(self):
        self.db.create_task("t7", "video", "demo.mp4", "YOLOv10n", "best.pt", 0.35)
        batch = [{"frame_index": i, "defect_type": "Crush", "confidence": 0.80, "mileage": "K5+0", "bbox": (1, 1, 5, 5)} for i in range(500)]
        self.db.insert_records("t7", batch)
        self.assertTrue(self.db.delete_task("t7"))
        cnt = self.db.conn.execute("SELECT COUNT(*) FROM detection_records WHERE task_id='t7'").fetchone()[0]
        self.assertEqual(cnt, 0)

    def test_T8_legacy_unindexed_db_migration(self):
        legacy_path = Path(self.tmp.name) / "legacy.db"
        conn = sqlite3.connect(str(legacy_path))
        conn.execute(
            "CREATE TABLE detection_records (id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL, "
            "frame_index INTEGER NOT NULL, defect_type TEXT NOT NULL, confidence REAL NOT NULL, "
            "timestamp TEXT NOT NULL, mileage TEXT, bbox_x REAL, bbox_y REAL, bbox_w REAL, bbox_h REAL, "
            "created_at TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        conn.commit()
        conn.close()
        migrated = DatabaseManager(str(legacy_path))
        indexes = {r[0] for r in migrated.conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        migrated.close()
        self.assertIn("idx_records_task", indexes)

    def test_bounded_roi_bitmap_cache_eviction_and_hits(self):
        cache = BoundedROILabelCache(max_entries=16)
        frame = np.zeros((512, 512, 3), dtype=np.uint8)
        for _ in range(50):
            cache.draw_in_place(frame, [(20, 40, 120, 140, 0, 0.87), (200, 200, 300, 320, 6, 0.78)])
        self.assertLessEqual(len(cache._cache), 16)
        self.assertGreater(cache.hit_rate, 95.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

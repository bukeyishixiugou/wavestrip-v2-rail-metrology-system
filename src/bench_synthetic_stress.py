#!/usr/bin/env python3
"""Synthetic 2048x2000 Coupled Stress Benchmark (Zero Proprietary Data).

Exercises the bounded ROI label cache + 32-row batched SQLite persistence loop
across synthetic 2048x2000 frames (default 1000 frames) and reports latency
percentiles (P50/P90/P95/P99), cache hit rate, zero-loss DB verification, and
post-warmup RSS memory delta.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil

from database_manager import DatabaseManager
from roi_bitmap_cache import BoundedROILabelCache


def run_stress(n_frames: int = 1000, batch_size: int = 32, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    proc = psutil.Process(os.getpid())
    cache = BoundedROILabelCache(max_entries=2048)

    # Pre-allocate a synthetic 2048x2000 rail-like frame buffer
    frame = rng.integers(80, 180, size=(2000, 2048, 3), dtype=np.uint8)
    # Realistic discrete confidence distribution yielding ~1.8 detections/frame
    sample_boxes_pool = [
        [(200, 300, 420, 460, 0, 0.87), (900, 1100, 1150, 1280, 6, 0.78)],
        [(500, 600, 680, 790, 1, 0.82)],
        [(150, 1200, 350, 1380, 2, 0.76), (1200, 400, 1460, 560, 7, 0.84), (700, 900, 820, 1020, 4, 0.71)],
        [(300, 800, 460, 920, 0, 0.87)],
        [(1000, 1300, 1250, 1500, 6, 0.78), (600, 200, 750, 360, 3, 0.91)],
    ]

    with tempfile.TemporaryDirectory() as td:
        db = DatabaseManager(str(Path(td) / "stress_test.db"))
        task_id = "synthetic_stress_2048x2000"
        db.create_task(task_id, "synthetic_video", "synthetic://2048x2000", "YOLOv10n", "none", 0.35)

        # Warmup (20 frames) so allocator pools stabilize before RSS baseline
        for i in range(20):
            cache.draw_in_place(frame, sample_boxes_pool[i % len(sample_boxes_pool)])

        rss_start_mb = proc.memory_info().rss / (1024 * 1024)
        pending = []
        lat_ms = []
        flush_ms = []
        total_dets = 0

        t_start = time.perf_counter()
        for fidx in range(n_frames):
            t0 = time.perf_counter()
            boxes = sample_boxes_pool[fidx % len(sample_boxes_pool)]
            cache.draw_in_place(frame, boxes)
            for x1, y1, x2, y2, cid, conf in boxes:
                pending.append(
                    {
                        "frame_index": fidx,
                        "defect_type": cache.class_map[cid],
                        "confidence": conf,
                        "mileage": f"K0+{fidx * 0.2:.1f}",
                        "bbox": (x1, y1, x2 - x1, y2 - y1),
                    }
                )
                total_dets += 1
            if len(pending) >= batch_size:
                tf0 = time.perf_counter()
                db.insert_records(task_id, pending)
                flush_ms.append((time.perf_counter() - tf0) * 1000.0)
                pending.clear()
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

        if pending:
            tf0 = time.perf_counter()
            db.insert_records(task_id, pending)
            flush_ms.append((time.perf_counter() - tf0) * 1000.0)
            pending.clear()

        total_sec = time.perf_counter() - t_start
        rss_end_mb = proc.memory_info().rss / (1024 * 1024)
        rows = db.get_records_by_task(task_id, limit=total_dets + 100)
        db.update_task_status(task_id, "finished")
        db.close()

    arr = np.array(lat_ms, dtype=np.float64)
    farr = np.array(flush_ms, dtype=np.float64) if flush_ms else np.array([0.0])
    return {
        "n_frames": n_frames,
        "resolution": "2048x2000",
        "total_sec": round(total_sec, 3),
        "draw_and_db_fps": round(n_frames / total_sec, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "total_dets": total_dets,
        "db_verified_rows": len(rows),
        "db_flushes": len(flush_ms),
        "db_flush_p50_ms": round(float(np.percentile(farr, 50)), 3),
        "cache_entries": len(cache._cache),
        "cache_hit_rate_pct": round(cache.hit_rate, 2),
        "rss_start_mb": round(rss_start_mb, 2),
        "rss_end_mb": round(rss_end_mb, 2),
        "rss_delta_mb": round(rss_end_mb - rss_start_mb, 2),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    res = run_stress(n_frames=args.frames, batch_size=args.batch_size)
    print(json.dumps(res, indent=2))

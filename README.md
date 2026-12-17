# WaveStrip-v2 & High-Throughput 2048×2000 Rail Inspection System Engineering

Official reproducibility repository for:
> **Pretrained-Preserving Frequency-Spatial Residual Detection and High-Throughput System Engineering for 2048×2000 Metro Rail Surface Inspection**  
> *Zixin Dai, Xu Lei* (Submitted to *Measurement*, Elsevier)

## Included Non-Confidential Artifacts (6 Core Modules)
1. **PyTorch `WaveStrip-v2` Residual Plug-in** (`src/wavestrip_v2_core.py`): `ResHaarDownsample` (frozen 2D Haar LH/HL/HH high-pass residual at P2/P3) + `ResStripWrapper` (orthogonal `1×9 + 9×1` strip residual at P3/P4) with channel-wise zero-initialized gates preserving 100% of COCO pretrained tensors (`InitMaxDiff = 0.0`).
2. **Deterministic `InitMaxDiff = 0.0` Unit Test** (`tests/test_wavestrip_init.py`): Verifies exact zero-init identity before fine-tuning and frozen Haar filter-bank status.
3. **NEU-DET Split, Training & Gate Extraction** (`src/make_neu.py`, `src/train_wavestrip_v2.py`, `configs/neu_det_example.yaml`): Cross-regime validation on public NEU-DET (1,800 images, 6 classes, 1,440/360 split).
4. **Headless Bounded ROI Bitmap Cache** (`src/roi_bitmap_cache.py`): In-place OpenCV bounding-box drawing + pre-rendered ROI label patch cache (`max_entries=2048`), eliminating the 56% full-frame PIL rendering bottleneck (`7.6×` draw speedup).
5. **`DatabaseManager` & T1–T8 Automated SQLite Unit-Test Suite** (`src/database_manager.py`, `tests/test_database_t1_t8.py`): Single-transaction batched commits (`349×` speedup), B-tree `task_id` index, cascading delete, CSV ledger export, and legacy DB migration.
6. **Synthetic 2048×2000 1,000-Frame Stress Harness & Anonymized Trace** (`src/bench_synthetic_stress.py`, `data/anonymized_stress_1000_trace.json`): Reproduces zero-loss batched persistence, cache hit convergence, and flat post-warmup RSS without proprietary metro imagery.

## Quick Start & Automated Verification
```bash
pip install -r requirements.txt

# Run InitMaxDiff == 0.0 + SQLite T1-T8 + Bounded ROI Cache tests
python -m unittest discover -s tests -v

# Run synthetic 2048x2000 1,000-frame coupled draw + SQLite stress test
python src/bench_synthetic_stress.py --frames 1000 --batch-size 32
```

## Data Confidentiality Statement
The NEU-DET steel surface defect dataset is publicly available. Raw proprietary urban metro rail imagery and the production commissioning SQLite database are governed by transit infrastructure confidentiality agreements and are **not** included in this repository. All released code, synthetic stress benchmarks, and anonymized timing traces are provided under the MIT License.

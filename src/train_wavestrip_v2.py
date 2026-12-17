#!/usr/bin/env python
"""Training & evaluation entrypoint for WaveStrip-YOLO v2 (Zero-Init Residual Plug-in)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER

from wavestrip_v2_core import apply_wavestrip_v2

AUG_DEFAULT = dict(
    mosaic=1.0, mixup=0.0, copy_paste=0.0, erasing=0.4,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1,
    scale=0.5, shear=0.0, perspective=0.0, fliplr=0.5, flipud=0.0,
    auto_augment="randaugment",
)


def make_trainer_cls(use_hwd: bool, use_strip: bool, strip_k: int):
    class WaveStripV2Trainer(DetectionTrainer):
        def setup_model(self):
            ckpt = super().setup_model()
            info = apply_wavestrip_v2(
                self.model, use_hwd=use_hwd, use_strip=use_strip, strip_k=strip_k
            )
            n_params = sum(p.numel() for p in self.model.parameters())
            LOGGER.info(
                f"[WaveStrip-v2] Wrapped (hwd={use_hwd}, strip={use_strip}, k={strip_k}): "
                f"params={n_params:,}, wrapped={info['wrapped']}"
            )
            return ckpt

    return WaveStripV2Trainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "rsdds.yaml"))
    ap.add_argument("--model", default=str(ROOT / "weights" / "yolo11n.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-hwd", action="store_true")
    ap.add_argument("--no-strip", action="store_true")
    ap.add_argument("--strip-k", type=int, default=9)
    args = ap.parse_args()

    use_hwd = not args.no_hwd
    use_strip = not args.no_strip
    overrides = dict(
        model=args.model,
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=0,
        seed=args.seed,
        workers=args.workers,
        project=str(ROOT / "runs"),
        name=args.tag,
        exist_ok=True,
        amp=not args.no_amp,
        plots=True,
        val=True,
        verbose=True,
        close_mosaic=10,
        **AUG_DEFAULT,
    )

    trainer_cls = make_trainer_cls(use_hwd, use_strip, args.strip_k)
    trainer = trainer_cls(overrides=overrides)
    t0 = time.time()
    trainer.train()
    train_h = (time.time() - t0) / 3600.0

    best = ROOT / "runs" / args.tag / "weights" / "best.pt"
    eval_model = YOLO(str(best) if best.is_file() else args.model)
    met = eval_model.val(
        data=args.data,
        split="test",
        imgsz=args.imgsz,
        device=0,
        plots=False,
        verbose=False,
    )

    n_params = sum(p.numel() for p in eval_model.model.parameters())
    # Record learned residual gamma magnitudes for mechanism evidence
    gammas = {}
    for name, p in eval_model.model.named_parameters():
        if name.endswith(".gamma"):
            gammas[name] = round(float(p.detach().abs().mean().item()), 5)

    out = {
        "tag": args.tag,
        "version": "v2_zero_init_residual",
        "base_model": args.model,
        "use_hwd": use_hwd,
        "use_strip": use_strip,
        "strip_k": args.strip_k,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "amp": not args.no_amp,
        "epochs": args.epochs,
        "seed": args.seed,
        "params": n_params,
        "gamma_abs_mean": gammas,
        "mAP50": float(met.box.map50),
        "mAP50_95": float(met.box.map),
        "precision": float(met.box.mp),
        "recall": float(met.box.mr),
        "train_hours": round(train_h, 3),
    }
    try:
        out["per_class_AP5095"] = [float(x) for x in met.box.ap50_95]
    except Exception:
        pass
    try:
        out["per_class_AP50"] = [float(x) for x in met.box.ap50]
    except Exception:
        pass

    rf = ROOT / "results" / f"{args.tag}_s{args.seed}.json"
    rf.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[RESULT]", json.dumps({k: v for k, v in out.items() if not k.startswith("per_class")}, indent=2), flush=True)
    print(f"[RESULT] wrote {rf}", flush=True)


if __name__ == "__main__":
    main()

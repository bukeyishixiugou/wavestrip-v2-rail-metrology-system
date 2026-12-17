#!/usr/bin/env python
"""Build the NEU-DET split described in the manuscript.

1800 images -> 1440 train+val / 360 test (8:2), then 10% of the train half is
held out as validation for hyper-parameter selection, giving
1296 train / 144 val / 360 test.
"""
from __future__ import annotations
import random, shutil, yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "neu_src" / "data" / "NEU-DET"
DST = ROOT / "data" / "NEU-DET"
NAMES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']
SEED = 0


def main():
    items = []
    for split in ("train", "test"):
        ip = SRC / split / "images"
        lp = SRC / split / "labels"
        if not ip.is_dir():
            continue
        for img in sorted(ip.glob("*")):
            lab = lp / (img.stem + ".txt")
            if lab.is_file():
                items.append((img, lab))
    print(f"found {len(items)} labelled images")

    rnd = random.Random(SEED)
    rnd.shuffle(items)

    n_test = int(round(0.2 * len(items)))
    test_items = items[:n_test]
    rest = items[n_test:]
    n_val = int(round(0.1 * len(rest)))
    val_items = rest[:n_val]
    train_items = rest[n_val:]
    print(f"train={len(train_items)} val={len(val_items)} test={len(test_items)}")

    for split, group in (("train", train_items), ("valid", val_items), ("test", test_items)):
        (DST / split / "images").mkdir(parents=True, exist_ok=True)
        (DST / split / "labels").mkdir(parents=True, exist_ok=True)
        for img, lab in group:
            shutil.copy2(img, DST / split / "images" / img.name)
            shutil.copy2(lab, DST / split / "labels" / lab.name)

    cfg = {
        "path": str(DST).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(NAMES),
        "names": NAMES,
    }
    yml = ROOT / "data" / "neu_det.yaml"
    yml.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"wrote {yml}")


if __name__ == "__main__":
    main()

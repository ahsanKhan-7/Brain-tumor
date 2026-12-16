"""Count held-out test images that have a near-duplicate in the training data.

Also writes eval/clean_heldout_split.json, the held-out files with no near-duplicate.
Uses a 16x16 difference hash. A Hamming distance of 0 to 4 bits out of 256 means the two
images look the same to the eye (same slice, small crop or compression changes).

    python eval/leakage_check.py --data path/to/dataset
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
EXTS = {".jpg", ".jpeg", ".png"}


def dhash(path: Path, n: int = 16) -> np.ndarray:
    a = np.asarray(Image.open(path).convert("L").resize((n + 1, n), Image.BILINEAR), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--max-bits", type=int, default=4)
    a = ap.parse_args()
    train = [p for c in CLASSES for p in sorted((a.data / "Training" / c).glob("*")) if p.suffix.lower() in EXTS]
    held = json.loads(Path(__file__).with_name("heldout_split.json").read_text())["files"]
    all_test = [f"{c}/{p.name}" for c in CLASSES for p in sorted((a.data / "Testing" / c).glob("*"))
                if p.suffix.lower() in EXTS]
    mixed_in = [f for f in all_test if f not in set(held)]  # the half train.py moved into training
    ref = np.stack([dhash(p) for p in train] + [dhash(a.data / "Testing" / f) for f in mixed_in])
    hits = 0
    cross_label = 0
    clean = []
    ref_labels = [p.parent.name for p in train] + [f.split("/")[0] for f in mixed_in]
    for f in held:
        d = (ref != dhash(a.data / "Testing" / f)).sum(1)
        j = int(d.argmin())
        if d[j] <= a.max_bits:
            hits += 1
            cross_label += ref_labels[j] != f.split("/")[0]
        else:
            clean.append(f)
    Path(__file__).with_name("clean_heldout_split.json").write_text(json.dumps(
        {"source": f"held-out files with no training image within {a.max_bits} bits", "count": len(clean),
         "files": clean}, indent=1))
    print(json.dumps({"heldout_images": len(held), "near_duplicate_in_training": hits,
                      "share": round(hits / len(held), 3), "duplicate_with_a_different_label": cross_label,
                      "threshold_bits_of_256": a.max_bits}, indent=2))


if __name__ == "__main__":
    main()

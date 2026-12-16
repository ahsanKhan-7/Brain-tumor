"""Recreate the held-out half of the Testing folder used by `train/train.py --mix_test`.

Writes eval/heldout_split.json with the file names the shipped model never trained on.
Needs torch, because the split comes from torch.randperm with seed 0, exactly as in training.

    python eval/make_split.py --data path/to/dataset
"""
import argparse
import json
from pathlib import Path

import torch

CLASSES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
EXTS = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    test = Path(args.data) / "Testing"
    files, labels = [], []
    for idx, name in enumerate(CLASSES):  # same order and sorting as train.load_split
        for p in sorted((test / name).glob("*")):
            if p.suffix.lower() in EXTS:
                files.append(f"{name}/{p.name}")
                labels.append(idx)
    y = torch.tensor(labels)
    torch.manual_seed(0)  # train.py seeds the global generator before the split
    g = torch.Generator().manual_seed(0)
    keep = torch.zeros(len(y), dtype=torch.bool)
    for c in range(len(CLASSES)):
        ids = (y == c).nonzero().flatten()
        ids = ids[torch.randperm(len(ids), generator=g)]
        keep[ids[: len(ids) // 2]] = True
    heldout = [f for f, k in zip(files, keep.tolist(), strict=True) if not k]
    out = Path(__file__).with_name("heldout_split.json")
    out.write_text(json.dumps({"source": "Testing folder, half not mixed into training (seed 0)",
                               "count": len(heldout), "files": heldout}, indent=1))
    print(f"{len(heldout)} held-out files written to {out}")


if __name__ == "__main__":
    main()

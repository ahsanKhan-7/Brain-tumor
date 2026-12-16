"""Evaluate the shipped ONNX model with the same preprocessing the API uses.

    python eval/evaluate.py --data path/to/dataset                 # held-out half (198 images)
    python eval/evaluate.py --data path/to/dataset --split clean   # held-out images with no training twin
    python eval/evaluate.py --data path/to/dataset --split testing # whole Testing folder (394)

Prints accuracy, per-class precision, recall and F1, macro F1, the confusion matrix,
expected calibration error, and per-image CPU latency. `--json` gives machine-readable output.
The whole Testing folder is NOT a clean test for the shipped model: half of it was used in
training (`--mix_test`). It is reported only to show the gap.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.index import CLASSES, preprocess, session, softmax  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png"}


def load_items(data: Path, split: str) -> list[tuple[Path, int]]:
    test = data / "Testing"
    if split in ("heldout", "clean"):
        manifest = "heldout_split.json" if split == "heldout" else "clean_heldout_split.json"
        names = json.loads((Path(__file__).with_name(manifest)).read_text())["files"]
        return [(test / n, CLASSES.index(n.split("/")[0])) for n in names]
    return [(p, i) for i, c in enumerate(CLASSES) for p in sorted((test / c).glob("*")) if p.suffix.lower() in EXTS]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return (round(c - h, 3), round(c + h, 3))


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def run(data: Path, split: str) -> dict:
    items = load_items(data, split)
    sess = session()
    probs, ms = [], []
    for path, _ in items:
        img = Image.open(path)
        img.load()
        t = time.perf_counter()
        _, x = preprocess(img)
        logits, _ = sess.run(None, {"image": x})
        ms.append((time.perf_counter() - t) * 1000)
        probs.append(softmax(logits[0]))
    p = np.stack(probs)
    y = np.array([lbl for _, lbl in items])
    pred = p.argmax(1)
    k = len(CLASSES)
    cm = np.zeros((k, k), dtype=int)
    for t, q in zip(y, pred, strict=True):
        cm[t, q] += 1
    per_class = {}
    for i, c in enumerate(CLASSES):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i].sum() if cm[i].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[c] = {"precision": round(float(prec), 3), "recall": round(float(rec), 3),
                        "f1": round(float(f1), 3), "support": int(cm[i].sum())}
    conf = p.max(1)
    lat = np.array(ms)
    return {
        "split": split, "images": len(items),
        "accuracy": round(float((pred == y).mean()), 4),
        "accuracy_95ci": wilson(int((pred == y).sum()), len(y)),
        "macro_f1": round(float(np.mean([v["f1"] for v in per_class.values()])), 4),
        "per_class": per_class,
        "confusion_matrix": {"rows_true_cols_pred": CLASSES, "matrix": cm.tolist()},
        "ece_10_bins": round(ece(conf, pred == y), 4),
        "low_confidence_share": round(float((conf < 0.60).mean()), 4),
        "accuracy_when_confident": round(float((pred == y)[conf >= 0.60].mean()), 4) if (conf >= 0.60).any() else None,
        "latency_ms": {q: round(float(np.percentile(lat, n)), 2) for q, n in (("p50", 50), ("p95", 95), ("p99", 99))},
        "hardware": f"{platform.machine()}, {platform.processor() or 'cpu'}, onnxruntime CPU, 1 intra-op thread",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", choices=["heldout", "clean", "testing"], default="heldout")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    r = run(a.data, a.split)
    if a.json:
        print(json.dumps(r, indent=2))
        return 0
    print(f"{r['split']}: {r['images']} images, accuracy {r['accuracy']:.3f} (95% CI {r['accuracy_95ci']}), macro F1 {r['macro_f1']:.3f}, "
          f"ECE {r['ece_10_bins']:.3f}")
    for c, v in r["per_class"].items():
        print(f"  {c:<18} precision {v['precision']:.3f} recall {v['recall']:.3f} f1 {v['f1']:.3f} n={v['support']}")
    print("  confusion (rows true, cols predicted):", r["confusion_matrix"]["matrix"])
    print(f"  below 60% confidence: {r['low_confidence_share']:.1%}, accuracy above it: {r['accuracy_when_confident']}")
    print(f"  latency ms p50 {r['latency_ms']['p50']} p95 {r['latency_ms']['p95']} p99 {r['latency_ms']['p99']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

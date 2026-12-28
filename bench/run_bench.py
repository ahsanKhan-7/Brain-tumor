"""Latency of POST /api/analyze in-process (model, heatmap and fallback report; no LLM, no network).

    python bench/run_bench.py --requests 100
"""
from __future__ import annotations

import argparse
import io
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.pop("GROQ_API_KEY", None)
os.environ.setdefault("RATE_LIMIT_PER_MINUTE", "1000000")

from fastapi.testclient import TestClient  # noqa: E402

import api.index as m  # noqa: E402


def scan(size: int) -> bytes:
    yy, xx = np.mgrid[0:size, 0:size]
    img = ((((yy - size / 2) ** 2 + (xx - size / 2) ** 2) < (size * 0.4) ** 2) * 100).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=100)
    ap.add_argument("--size", type=int, default=512)
    a = ap.parse_args()
    m.RATE_LIMIT_PER_MINUTE = 10**9
    c = TestClient(m.app)
    body = scan(a.size)
    t = time.perf_counter()
    c.post("/api/analyze", files=[("files", ("s.png", body, "image/png"))])
    cold = (time.perf_counter() - t) * 1000
    ms = []
    for _ in range(a.requests):
        t = time.perf_counter()
        r = c.post("/api/analyze", files=[("files", ("s.png", body, "image/png"))])
        ms.append((time.perf_counter() - t) * 1000)
        assert r.status_code == 200
    p = np.percentile(ms, [50, 95, 99])
    print(f"{os.cpu_count()} vCPU {platform.machine()}, Python {platform.python_version()}, onnxruntime CPU 1 thread")
    print(f"first request (loads the model): {cold:.0f} ms")
    print(f"POST /api/analyze, one {a.size}x{a.size} image, n={a.requests}: P50 {p[0]:.1f} ms, P95 {p[1]:.1f} ms, P99 {p[2]:.1f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())

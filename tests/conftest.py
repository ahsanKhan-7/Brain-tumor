import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def png(arr: np.ndarray, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture()
def scan_bytes() -> bytes:
    """A grayscale image with a bright blob, shaped like an axial slice. Not a real scan."""
    yy, xx = np.mgrid[0:256, 0:256]
    head = ((yy - 128) ** 2 / 110**2 + (xx - 128) ** 2 / 90**2) < 1
    blob = ((yy - 100) ** 2 + (xx - 150) ** 2) < 20**2
    img = (head * 90 + blob * 120).astype(np.uint8)
    return png(img)


@pytest.fixture()
def client(monkeypatch):
    from fastapi.testclient import TestClient

    import api.index as m
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    m._hits.clear()
    return TestClient(m.app)

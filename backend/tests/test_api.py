import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from surfacetype.api import create_app
from surfacetype.config import Settings
from synthetic import building_scene


@pytest.fixture()
def client(tmp_path):
    app = create_app(Settings(data_dir=tmp_path, segmenter="classic", geometry="classic"))
    return TestClient(app)


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def test_upload_analyze_segment_roundtrip(client):
    s = building_scene()
    r = client.post("/api/images", files={"file": ("wall.jpg", _png(s["image"]), "image/jpeg")})
    assert r.status_code == 200, r.text
    meta = r.json()
    assert (meta["width"], meta["height"]) == (960, 640)
    iid = meta["id"]

    # Same bytes give the same id.
    assert client.post("/api/images", files={"file": ("x.jpg", _png(s["image"]), "image/jpeg")}).json()["id"] == iid

    a = client.post(f"/api/images/{iid}/analyze")
    assert a.status_code == 200, a.text
    summary = a.json()
    assert summary["geometry"]["source"] == "classic"
    assert summary["lines"]["segments"] > 20
    for name in summary["layers"]:
        lr = client.get(f"/api/images/{iid}/layers/{name}.png")
        assert lr.status_code == 200 and lr.headers["content-type"] == "image/png"

    seg = client.post(f"/api/images/{iid}/segment", json={"points": [{"x": 300, "y": 330, "label": 1}]})
    assert seg.status_code == 200, seg.text
    out = seg.json()
    mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(out["mask_png"])))) > 127
    assert mask.shape == (640, 960)
    assert (mask & s["wall"]).sum() / (mask | s["wall"]).sum() > 0.8


def test_rejects_bad_input(client):
    assert client.post("/api/images", files={"file": ("x.jpg", b"not an image", "image/jpeg")}).status_code == 400
    assert client.get("/api/images/zzzz").status_code == 400
    assert client.get("/api/images/0123456789abcdef").status_code == 404

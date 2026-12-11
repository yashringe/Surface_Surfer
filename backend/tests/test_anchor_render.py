import base64
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from surfacetype.anchor import fit_quad, planar_anchor_from_quad, quad_fit_score
from surfacetype.api import create_app
from surfacetype.config import Settings
from surfacetype.render import PaintStyle, TextItem, composite_paint, project_coverage
from synthetic import building_scene

TRUE_QUAD = np.array([[110, 90], [880, 170], [880, 500], [110, 590]], float)


def test_quad_recovers_wall_corners_despite_pipe():
    s = building_scene()
    q = fit_quad(s["wall"])  # the pipe splits the wall in two
    assert np.abs(q - TRUE_QUAD).max() < 6
    assert quad_fit_score(s["wall"], q) > 0.97


def test_anchor_maps_surface_corners_and_proportions():
    s = building_scene()
    a = planar_anchor_from_quad(fit_quad(s["wall"]), (960, 640), s["wall"])
    corners = np.array([[0, 0], [a.size[0], 0], [a.size[0], a.size[1]], [0, a.size[1]]], float)
    assert np.abs(a.to_surface(TRUE_QUAD) - corners).max() < 0.02
    # The wall texture is 1200 x 800, so height / width should be near 0.67.
    assert 0.45 < a.size[1] < 0.9, a.size


def test_paint_follows_texture_and_stays_behind_pipe():
    s = building_scene()
    a = planar_anchor_from_quad(fit_quad(s["wall"]), (960, 640), s["wall"])
    item = TextItem("SAM", (a.size[0] / 2, a.size[1] / 2), 0.5 * a.size[1])
    cov = project_coverage(a, [item], (960, 640))
    assert cov[s["pipe"]].max() < 0.05  # occluder in front stays clean
    assert cov[~s["wall"] & ~s["pipe"]].max() < 0.05  # nothing outside the wall
    out = composite_paint(s["image"], cov, s["wall"], PaintStyle())
    painted = cov > 0.9
    assert painted.sum() > 2000
    # Brick and mortar still show through the paint: brightness varies like the wall does.
    lum_out = out[painted].mean(1)
    lum_in = s["image"][painted].mean(1)
    assert np.corrcoef(lum_out, lum_in)[0, 1] > 0.5
    assert lum_out.mean() > lum_in.mean() + 30  # white paint is brighter than brick
    assert np.array_equal(out[cov == 0], s["image"][cov == 0])  # untouched elsewhere


def test_anchor_endpoint(tmp_path):
    c = TestClient(create_app(Settings(data_dir=tmp_path, segmenter="classic", geometry="classic")))
    s = building_scene()
    buf = io.BytesIO()
    Image.fromarray(s["image"]).save(buf, format="PNG")
    iid = c.post("/api/images", files={"file": ("w.png", buf.getvalue(), "image/png")}).json()["id"]
    m = io.BytesIO()
    Image.fromarray(s["wall"].astype(np.uint8) * 255).save(m, format="PNG")
    r = c.post(f"/api/images/{iid}/anchors", json={"mask_png": base64.b64encode(m.getvalue()).decode()})
    assert r.status_code == 200, r.text
    a = r.json()
    assert a["kind"] == "plane" and a["fit_score"] > 0.95 and len(a["homography"]) == 9
    assert a["depth_check"] is None  # classic geometry has no depth to check against
    assert 0.02 <= a["appearance"]["surface_albedo"] <= 0.9


def test_corrected_corners_extend_surface_but_keep_occluders():
    from surfacetype.anchor import visible_with_corrected_corners

    s = building_scene()
    partial = s["wall"].copy()
    partial[:, 700:] = False  # the selection missed the right end of the wall
    partial[250:420, 250:400] = False  # and a patch in the middle
    for rgb in (None, s["image"]):
        vis = visible_with_corrected_corners(partial, TRUE_QUAD, rgb)
        assert vis[330, 800]  # missed end restored
        assert not vis[330, 530]  # the pipe stays an occluder
        assert not vis[40, 500]  # nothing outside the corrected outline
    assert vis[330, 320]  # with the photo, the missed middle patch is restored too
    assert (vis & s["pipe"]).sum() < 0.05 * s["pipe"].sum()

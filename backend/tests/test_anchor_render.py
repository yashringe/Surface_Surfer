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


def test_planar_region_picks_clicked_face_only():
    from surfacetype.anchor import planar_region
    from synthetic import corner_scene

    s = corner_scene()
    # The selection covers the whole building, as a "largest mask" from SAM would.
    out = planar_region(s["points"], s["normals"], s["valid"], s["building"], seed=(150, 320))
    assert out is not None
    region, n, c = out
    assert np.degrees(np.arccos(min(1.0, abs(float(n @ s["nA"]))))) < 2
    iou = (region & s["faceA"]).sum() / (region | s["faceA"]).sum()
    assert iou > 0.95, iou
    assert (region & s["faceB"]).sum() == 0
    assert (region & s["tree"]).sum() == 0  # in front of the wall: an occluder
    assert (region & s["window"]).sum() < 0.05 * s["window"].sum()  # recessed glass


def test_metric_anchor_maps_wall_points_in_metres():
    from surfacetype.anchor import metric_anchor, planar_region
    from synthetic import corner_scene

    s = corner_scene()
    region, n, c = planar_region(s["points"], s["normals"], s["valid"], s["building"], seed=(150, 320))
    a = metric_anchor(region, n, c, s["K"], region)
    # Two points 1 m apart along the wall must be 1 surface unit apart.
    X = s["points"][300, 100].astype(float)
    ux = np.cross(s["nA"], [0, 1.0, 0]); ux /= np.linalg.norm(ux)
    Y = X + ux  # 1 m further along the wall, horizontally
    y_img = s["K"] @ Y
    y_img = y_img[:2] / y_img[2]
    uv = a.to_surface(np.array([[100.5, 300.5], y_img]))
    assert abs(np.linalg.norm(uv[1] - uv[0]) - 1.0) < 0.03
    assert abs(uv[1][1] - uv[0][1]) < 0.03  # horizontal on the wall stays horizontal in (u, v)
    assert 1.0 < a.size[1] < 6.0 and a.size[0] > 3.0


def test_anchor_endpoint_keeps_clicked_face_with_depth(tmp_path):
    """With depth from the analysis, a selection spanning a building corner gives an anchor
    for the clicked face only, in metres, with the tree and window left out."""
    from synthetic import corner_scene
    from surfacetype.store import ImageStore

    s = corner_scene()
    c = TestClient(create_app(Settings(data_dir=tmp_path, segmenter="classic", geometry="classic")))
    buf = io.BytesIO()
    Image.fromarray(s["image"]).save(buf, format="PNG")
    iid = c.post("/api/images", files={"file": ("c.png", buf.getvalue(), "image/png")}).json()["id"]
    # Stand in for a depth-model analysis at full resolution.
    store = ImageStore(tmp_path)
    store.save_array(iid, "depth", s["points"][..., 2].astype(np.float32))
    store.save_array(iid, "normals", s["normals"].astype(np.float32))
    store.save_array(iid, "valid", s["valid"])
    h, w = s["valid"].shape
    store.save_analysis(iid, {
        "camera": {"intrinsics": s["K"].tolist()},
        "geometry": {"metric": True},
        "analysis_size": {"width": w, "height": h, "scale": 1.0},
    })
    m = io.BytesIO()
    Image.fromarray(s["building"].astype(np.uint8) * 255).save(m, format="PNG")
    r = c.post(f"/api/images/{iid}/anchors",
               json={"mask_png": base64.b64encode(m.getvalue()).decode(), "seed": [150, 320]})
    assert r.status_code == 200, r.text
    a = r.json()
    vis = np.asarray(Image.open(io.BytesIO(base64.b64decode(a["visible_png"])))) > 127
    assert (vis & s["faceB"]).sum() < 0.02 * s["faceB"].sum()
    assert (vis & s["tree"]).sum() < 0.05 * s["tree"].sum()
    assert (vis & s["window"]).sum() < 0.1 * s["window"].sum()
    assert (vis & s["faceA"] & ~s["tree"] & ~s["window"]).sum() > 0.85 * (s["faceA"] & ~s["tree"] & ~s["window"]).sum()
    n = np.array(a["normal"])
    assert np.degrees(np.arccos(min(1.0, abs(n @ s["nA"])))) < 5
    assert any("measured from depth" in t or "lines on the surface" in t for t in a["notes"])


def test_lines_correct_a_wrong_depth_angle():
    """The depth model's wall angle is off by 12 degrees; the brick courses fix the perspective."""
    from surfacetype.anchor import metric_anchor, planar_region, refine_with_lines
    from synthetic import corner_scene

    s = corner_scene()
    region, n, c = planar_region(s["points"], s["normals"], s["valid"], s["building"], seed=(150, 320))
    a = np.radians(12)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    n_bad = R @ n
    c_bad = float(np.median(s["points"][region] @ n_bad))
    bad = metric_anchor(region, n_bad, c_bad, s["K"], region)
    good = refine_with_lines(bad, s["image"], region)
    assert good is not None

    # Points along one mortar course (same height on the wall) must share one v.
    ux = np.cross(s["nA"], [0, 1.0, 0]); ux /= np.linalg.norm(ux)
    corner = np.array([0.5, 0.0, 10.0])
    along = np.linspace(-1.5, -6.0, 10)
    Y = corner + along[:, None] * ux + np.array([0, -0.5, 0])
    img_pts = (s["K"] @ Y.T).T
    img_pts = img_pts[:, :2] / img_pts[:, 2:]

    def spread(anchor):
        uv = anchor.to_surface(img_pts)
        return float(np.ptp(uv[:, 1])), uv

    bad_spread, _ = spread(bad)
    good_spread, uv = spread(good)
    assert good_spread < 0.02, good_spread
    assert good_spread < bad_spread / 3
    # Scale still roughly metric: 4.5 m along the wall.
    assert 3.6 < abs(uv[-1, 0] - uv[0, 0]) < 5.4
    assert any("lines on the surface" in t for t in good.notes)


def test_outline_edges_correct_angle_on_a_plain_wall():
    """No visible courses (a rendered or shaded wall): the roof and ground edges fix the angle."""
    from surfacetype.anchor import metric_anchor, planar_region, refine_with_lines
    from synthetic import corner_scene

    s = corner_scene()
    img = s["image"].copy()
    img[s["building"] & ~s["window"] & ~s["tree"]] = (140, 70, 60)  # plain render, no joints
    region, n, c = planar_region(s["points"], s["normals"], s["valid"], s["building"], seed=(150, 320))
    a = np.radians(12)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    n_bad = R @ n
    bad = metric_anchor(region, n_bad, float(np.median(s["points"][region] @ n_bad)), s["K"], region)
    good = refine_with_lines(bad, img, region)
    assert good is not None
    ux = np.cross(s["nA"], [0, 1.0, 0]); ux /= np.linalg.norm(ux)
    Y = np.array([0.5, -0.5, 10.0]) + np.linspace(-1.5, -6.0, 10)[:, None] * ux
    p = (s["K"] @ Y.T).T
    uv = good.to_surface(p[:, :2] / p[:, 2:])
    assert np.ptp(uv[:, 1]) < 0.05, np.ptp(uv[:, 1])


def test_vanishing_point_from_outline_edges():
    from surfacetype.anchor import _vp_from_outline, planar_region
    from synthetic import corner_scene

    s = corner_scene()
    region, *_ = planar_region(s["points"], s["normals"], s["valid"], s["building"], seed=(150, 320))
    ux = np.cross(s["nA"], [0, 1.0, 0])
    true = s["K"] @ ux
    vp = _vp_from_outline(region)
    assert vp is not None
    assert np.linalg.norm(vp[:2] / vp[2] - true[:2] / true[2]) < 0.01 * np.linalg.norm(true[:2] / true[2])

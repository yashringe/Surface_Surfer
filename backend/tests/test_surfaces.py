"""Surface detection, surface-based selection and curved anchors, through the HTTP API."""

import base64
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from surfacetype.api import create_app
from surfacetype.config import Settings
from surfacetype.store import ImageStore
from synthetic import cloth_scene, corner_scene, wall_ground_scene


def _with_depth(tmp_path, s):
    """Upload the scene's photo and stand in for a depth-model analysis at full resolution."""
    c = TestClient(create_app(Settings(data_dir=tmp_path, segmenter="classic", geometry="classic")))
    buf = io.BytesIO()
    Image.fromarray(s["image"]).save(buf, format="PNG")
    iid = c.post("/api/images", files={"file": ("p.png", buf.getvalue(), "image/png")}).json()["id"]
    store = ImageStore(tmp_path)
    store.save_array(iid, "depth", s["points"][..., 2].astype(np.float32))
    store.save_array(iid, "normals", s["normals"].astype(np.float32))
    store.save_array(iid, "valid", s["valid"].astype(bool))
    h, w = s["valid"].shape
    store.save_analysis(iid, {"camera": {"intrinsics": s["K"].tolist()}, "geometry": {"metric": True},
                              "analysis_size": {"width": w, "height": h, "scale": 1.0}})
    return c, iid


def _decode(png_b64: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(png_b64))))


def test_surfaces_split_building_sides(tmp_path):
    s = corner_scene()
    c, iid = _with_depth(tmp_path, s)
    r = c.get(f"/api/images/{iid}/surfaces")
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["available"] and len(out["surfaces"]) >= 3
    labels = _decode(out["labels_png"])
    assert labels.shape == s["valid"].shape

    def main_label(m):
        ids, counts = np.unique(labels[m], return_counts=True)
        return int(ids[np.argmax(counts)]), float(counts.max() / m.sum())

    a, share_a = main_label(s["faceA"])
    b, share_b = main_label(s["faceB"])
    t, _ = main_label(s["tree"])
    assert a and b and a != b and share_a > 0.95 and share_b > 0.95  # each side is one surface
    assert t not in (a, b)  # the tree in front is its own surface
    kinds = {sf["id"]: sf["kind"] for sf in out["surfaces"]}
    assert kinds[a] == kinds[b] == "flat"


def test_selection_from_surfaces_and_removal_click(tmp_path):
    s = corner_scene()
    c, iid = _with_depth(tmp_path, s)
    labels = _decode(c.get(f"/api/images/{iid}/surfaces").json()["labels_png"])
    a = int(np.bincount(labels[s["faceA"]]).argmax())
    b = int(np.bincount(labels[s["faceB"]]).argmax())
    r = c.post(f"/api/images/{iid}/selection", json={"surface_ids": [a]})
    m = _decode(r.json()["mask_png"]) > 127
    assert (m & s["faceA"]).sum() > 0.95 * s["faceA"].sum()
    assert (m & s["faceB"]).sum() < 0.02 * s["faceB"].sum()
    # Shift-click the other side to add it, then remove it again with an exclude click.
    bx, by = np.argwhere(s["faceB"])[len(np.argwhere(s["faceB"])) // 2][::-1]
    r = c.post(f"/api/images/{iid}/selection",
               json={"surface_ids": [a], "points": [{"x": float(bx), "y": float(by), "label": 1}]})
    m2 = _decode(r.json()["mask_png"]) > 127
    assert (m2 & s["faceB"]).sum() > 0.9 * s["faceB"].sum()
    # An exclude click inside a chosen surface removes the object found there (boxed in, so
    # never the whole surface): the rest of the wall stays selected.
    r = c.post(f"/api/images/{iid}/selection", json={"surface_ids": [a, b], "points": [
        {"x": float(bx), "y": float(by), "label": 0}]})
    m3 = _decode(r.json()["mask_png"]) > 127
    assert (m3 & s["faceB"]).sum() < (m2 & s["faceB"]).sum()
    assert (m3 & s["faceA"]).sum() > 0.95 * s["faceA"].sum()
    assert c.post(f"/api/images/{iid}/selection", json={"surface_ids": [99]}).status_code == 422


def test_cloth_is_one_curved_surface_and_gets_curved_coordinates(tmp_path):
    s = cloth_scene()
    c, iid = _with_depth(tmp_path, s)
    out = c.get(f"/api/images/{iid}/surfaces").json()
    labels = _decode(out["labels_png"])
    cl = int(np.bincount(labels[s["cloth"]]).argmax())
    assert (labels[s["cloth"]] == cl).mean() > 0.95
    assert {sf["id"]: sf["kind"] for sf in out["surfaces"]}[cl] == "curved"

    sel = c.post(f"/api/images/{iid}/selection", json={"surface_ids": [cl]}).json()
    r = c.post(f"/api/images/{iid}/anchors", json={"mask_png": sel["mask_png"], "seed": [320, 240]})
    assert r.status_code == 200, r.text
    a = r.json()
    assert a["kind"] == "curved" and a["uv_grid"] is not None
    g = a["uv_grid"]
    uv = np.frombuffer(base64.b64decode(g["data"]), "<f4").reshape(g["height"], g["width"], 2)
    # Across the middle row, u must grow by the cloth's arc length (folds included), not its
    # straight width: about 2.87 m for 2.2 m of curtain.
    row = uv[g["height"] // 2]
    xs = np.nonzero(s["cloth"][s["cloth"].shape[0] // 2])[0]
    gx0 = int((xs[0] + 1) * g["width"] / s["cloth"].shape[1])
    gx1 = int((xs[-1] - 1) * g["width"] / s["cloth"].shape[1])
    span = row[gx1, 0] - row[gx0, 0]
    assert 2.6 < span < 3.0, span
    assert abs(a["size"][1] - 2.0) < 0.15

    # Asking for a flat anchor on the same selection still works (one plane through the folds).
    r = c.post(f"/api/images/{iid}/anchors", json={"mask_png": sel["mask_png"], "shape": "flat"})
    assert r.status_code == 200 and r.json()["kind"] == "plane"


def test_surfaces_unavailable_without_depth(tmp_path):
    c = TestClient(create_app(Settings(data_dir=tmp_path, segmenter="classic", geometry="classic")))
    buf = io.BytesIO()
    Image.fromarray(np.full((40, 60, 3), 128, np.uint8)).save(buf, format="PNG")
    iid = c.post("/api/images", files={"file": ("p.png", buf.getvalue(), "image/png")}).json()["id"]
    out = c.get(f"/api/images/{iid}/surfaces").json()
    assert out["available"] is False
    assert c.post(f"/api/images/{iid}/selection", json={"surface_ids": []}).status_code == 409


def test_rounded_crease_still_splits_wall_from_ground():
    """Depth models round creases off; the wall and the ground must still be two surfaces."""
    from surfacetype.vision.surfaces import segment_surfaces
    from synthetic import wall_ground_scene

    s = wall_ground_scene()
    labels, info = segment_surfaces(s["points"], s["normals"], s["valid"])
    wall = np.bincount(labels[s["wall"]]).argmax()
    ground = np.bincount(labels[s["ground"]]).argmax()
    assert wall and ground and wall != ground
    assert (labels[s["wall"]] == wall).mean() > 0.95 and (labels[s["ground"]] == ground).mean() > 0.95
    kinds = {i.id: i.kind for i in info}
    assert kinds[wall] == kinds[ground] == "flat"


def test_broad_folds_wrap_when_their_surfaces_are_selected_together(tmp_path):
    """Broad, deep folds can come out as a few nearly flat facets. Selected together and
    anchored as one curved surface, writing still runs over the folds by their arc length."""
    import synthetic

    src = open(synthetic.__file__).read().replace("a, k = 0.12, 2 * np.pi / 0.6", "a, k = 0.2, 2 * np.pi / 1.6")
    ns: dict = {}
    exec(src, ns)
    s = ns["cloth_scene"]()
    c, iid = _with_depth(tmp_path, s)
    labels = _decode(c.get(f"/api/images/{iid}/surfaces").json()["labels_png"])
    ids = [int(i) for i in np.unique(labels[s["cloth"]]) if i and (labels[s["cloth"]] == i).mean() > 0.05]
    sel = c.post(f"/api/images/{iid}/selection", json={"surface_ids": ids}).json()
    m = _decode(sel["mask_png"]) > 127
    assert (m & s["cloth"]).sum() > 0.95 * s["cloth"].sum()
    a = c.post(f"/api/images/{iid}/anchors", json={"mask_png": sel["mask_png"], "shape": "curved"}).json()
    assert a["kind"] == "curved"
    row = s["cloth"].shape[0] // 2
    xs = np.nonzero(s["cloth"][row])[0]
    P = s["points"][row, xs]
    arc = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    g = a["uv_grid"]
    uv = np.frombuffer(base64.b64decode(g["data"]), "<f4").reshape(g["height"], g["width"], 2)
    gr = uv[g["height"] // 2]
    gx0 = int((xs[0] + 2) * g["width"] / s["cloth"].shape[1])
    gx1 = int((xs[-1] - 2) * g["width"] / s["cloth"].shape[1])
    assert abs((gr[gx1, 0] - gr[gx0, 0]) - arc) < 0.08 * arc


def test_find_wall_and_ground_by_name_without_text_prompts(tmp_path):
    """The classic segmenter (like SAM 2) has no text prompts: "wall" and "ground" are picked
    from the depth model's surfaces instead, returned with the surface ids they came from."""
    s = wall_ground_scene()
    c, iid = _with_depth(tmp_path, s)
    for concept, truth, other in (("wall", "wall", "ground"), ("ground", "ground", "wall")):
        r = c.post(f"/api/images/{iid}/propose", json={"concept": concept})
        assert r.status_code == 200, r.text
        found = r.json()
        assert found and found[0]["source"] == "surfaces" and found[0]["surface_ids"]
        m = _decode(found[0]["mask_png"]) > 127
        assert (m & s[truth]).sum() > 0.85 * s[truth].sum()
        assert (m & s[other]).sum() < 0.05 * s[other].sum()
    # On the building corner both sides are walls; the bigger one comes first, then the other.
    s = corner_scene()
    c, iid = _with_depth(tmp_path / "corner", s)
    found = c.post(f"/api/images/{iid}/propose", json={"concept": "wall"}).json()
    assert len(found) >= 2
    hits = [max(("faceA", "faceB"), key=lambda f: ((_decode(x["mask_png"]) > 127) & s[f]).sum()) for x in found[:2]]
    assert set(hits) == {"faceA", "faceB"}
    # A name it has no geometric meaning for finds nothing, rather than a wrong surface.
    assert c.post(f"/api/images/{iid}/propose", json={"concept": "poster"}).json() == []


def test_depth16_round_trip_and_relief_follows_the_light():
    """The browser decodes depth from depth16.png; relief marks bright folds as raised."""
    from surfacetype.pipeline import depth_png, relief_map
    rng = np.random.default_rng(1)
    depth = (0.7 + 0.3 * rng.random((40, 50))).astype(np.float32)
    valid = np.ones_like(depth, bool)
    valid[0, 0] = False
    img, lo, hi = depth_png(depth, valid)
    q = (img[..., 0].astype(np.float64) * 256 + img[..., 1]) / 65535
    back = lo + q * (hi - lo)
    assert np.abs(back - depth)[valid].max() < (hi - lo) / 30000
    assert img[0, 0, 2] == 0 and img[1, 1, 2] == 255
    # A sine of light and shade: the bright crests come out raised (above 128), the dark troughs low.
    x = np.linspace(0, 6 * np.pi, 300)
    shading = np.tile(0.5 + 0.4 * np.sin(x), (200, 1)).astype(np.float32)
    r = relief_map(shading, np.ones_like(shading, bool))
    crest, trough = int(np.argmax(np.sin(x[50:250]))) + 50, int(np.argmin(np.sin(x[50:250]))) + 50
    assert r[100, crest] > 150 and r[100, trough] < 106

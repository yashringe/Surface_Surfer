import cv2
import numpy as np

from surfacetype.models.base import Prompt
from surfacetype.models.classic import ClassicGeometry, ClassicSegmenter
from surfacetype.vision.intrinsic import decompose
from surfacetype.vision.lines import detect_segments, find_vanishing_points
from synthetic import building_scene


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def test_vanishing_point_of_brick_courses():
    s = building_scene()
    gray = cv2.cvtColor(s["image"], cv2.COLOR_RGB2GRAY)
    segs = detect_segments(gray)
    vps = find_vanishing_points(segs)
    assert vps, "no vanishing point found"
    # Expected horizontal VP: where the wall's top and bottom edges meet.
    top = np.cross([110, 90, 1], [880, 170, 1])
    bottom = np.cross([110, 590, 1], [880, 500, 1])
    expected = np.cross(top, bottom)
    expected = expected[:2] / expected[2]
    found = [vp.finite for vp in vps if vp.finite is not None]
    err = min(np.linalg.norm(f - expected) / np.linalg.norm(expected - [480, 320]) for f in found)
    assert err < 0.1, (found, expected)


def test_classic_segmenter_selects_wall_not_pipe_or_sky():
    s = building_scene()
    seg = ClassicSegmenter()
    # One click on the lit side must also pick up the shaded side behind the pipe.
    r = seg.segment("k", s["image"], Prompt(points=[(300, 330)], labels=[1]))
    assert iou(r.mask, s["wall"]) > 0.9
    assert (r.mask & s["pipe"]).sum() < 0.1 * s["pipe"].sum()


def test_negative_click_removes_occluder_that_leaked_in():
    s = building_scene()
    seg = ClassicSegmenter()
    r = seg.segment("k", s["image"], Prompt(points=[(300, 330), (750, 330), (530, 330)], labels=[1, 1, 0]))
    assert iou(r.mask, s["wall"]) > 0.9
    assert (r.mask & s["pipe"]).sum() < 0.1 * s["pipe"].sum()


def test_negative_click_excludes_region():
    s = building_scene()
    seg = ClassicSegmenter()
    r = seg.segment("k", s["image"], Prompt(points=[(300, 330), (530, 330)], labels=[1, 0]))
    assert not r.mask[330, 530]


def test_intrinsic_split_reconstructs_image():
    s = building_scene()
    intr = decompose(s["image"])
    from surfacetype.vision.filters import to_linear

    recon = intr.albedo * intr.shading[..., None]
    assert np.abs(recon - to_linear(s["image"])).mean() < 1e-3
    # The left-to-right lighting gradient should land in shading, not albedo.
    wall = s["wall"]
    left = intr.shading[:, 150:300][wall[:, 150:300]].mean()
    right = intr.shading[:, 700:850][wall[:, 700:850]].mean()
    assert left > right * 1.2


def test_classic_geometry_is_flagged_low_confidence():
    g = ClassicGeometry().estimate(building_scene()["image"])
    assert not g.metric and g.confidence.max() <= 0.1
    assert g.intrinsics[0, 0] > 0


def test_pick_surface_mask_prefers_whole_surface():
    from surfacetype.models.base import pick_surface_mask

    masks = np.zeros((3, 10, 10), bool)
    masks[0, :2, :2] = True  # a brick
    masks[1, :5, :5] = True  # a patch
    masks[2] = True  # the wall
    assert pick_surface_mask(masks, np.array([0.95, 0.9, 0.85])) == 2
    assert pick_surface_mask(masks, np.array([0.95, 0.9, 0.6])) == 1  # whole-wall mask too unsure


def test_text_renders_without_system_fonts():
    from surfacetype.render import TextItem, rasterize_text

    cov = rasterize_text(TextItem("SAM", (0.5, 0.2), 0.2, font_path="no-such-font.ttf"), (1.0, 0.4), 500)
    assert cov.max() > 0.9 and 0.02 < cov.mean() < 0.5

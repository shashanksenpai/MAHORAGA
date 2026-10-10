"""Solid body export and the offscreen renderer."""

import numpy as np

from fightkit.core.rng import make_rng
from fightkit.core.skeleton import Body
from fightkit.gen.synthesize import Event, synthesize
from fightkit.render.body import CAPSULE_PARTS, N_CAPSULES, capsules
from fightkit.render.raster import Camera, render_frame
from fightkit.render.sheet import technique_sheet


def _motion(body: Body | None = None):
    return synthesize([Event("cross", 4, 18)], body or Body(), make_rng(0), 30)


def test_capsules_shape_and_radii() -> None:
    m = _motion()
    c = capsules(m.joints, m.body)
    assert c.shape == (30, N_CAPSULES, 8) == (30, len(CAPSULE_PARTS), 8)
    assert np.isfinite(c).all() and (c[..., 6:] > 0).all()
    assert np.allclose(capsules(m.joints[0], m.body), c[0])  # works on a single frame too


def test_build_and_height_change_the_solid_body() -> None:
    j = _motion().joints[0]
    thin, heavy = capsules(j, Body(build=0.85)), capsules(j, Body(build=1.2))
    assert (heavy[:, 6] > thin[:, 6]).all()
    assert capsules(j, Body(height=1.95))[-1, 6] > capsules(j, Body(height=1.55))[-1, 6]  # head


def test_capsules_follow_the_skeleton() -> None:
    m = _motion()
    c = capsules(m.joints)
    names = [n for n, _ in CAPSULE_PARTS]
    k = names.index("l_forearm")
    assert np.allclose(c[:, k, :3], m.joints[:, 18]) and np.allclose(c[:, k, 3:6], m.joints[:, 20])


def test_render_frame_draws_a_figure() -> None:
    m = _motion()
    img = render_frame(m.joints[10], m.body, Camera(), (200, 240))
    assert img.shape == (240, 200, 3) and img.dtype == np.uint8
    assert (img != img[0, 0]).any(axis=-1).mean() > 0.03  # something other than background
    other = render_frame(m.joints[10], m.body, Camera(azimuth=-1.5), (200, 240))
    assert not np.array_equal(img, other)


def test_technique_sheet_smoke(tmp_path) -> None:
    out = technique_sheet(
        tmp_path / "s.png",
        names=["jab", "high_kick", "step_fwd"],
        cols=3,
        cell=(120, 140),
        azimuths=(-0.75,),
    )
    import cv2

    im = cv2.imread(str(out))
    assert im.shape == (140, 360, 3)

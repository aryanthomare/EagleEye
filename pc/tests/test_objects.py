from dataclasses import replace

import numpy as np
import pytest

from eagleeye.geometry import camera_center
from eagleeye.objects import measure, place_object
from eagleeye.placement_sim import CHAIR_H, _box, _line_of_sight, chair_parts, outline, sim_calib

CAL = sim_calib()


def chair_mask(d, visible=None):
    """Office chair with its nearest base edge at floor distance d; only the top `visible` metres if given."""
    edge = _line_of_sight(d)
    return outline(chair_parts("office", edge), CAL, None if visible is None else edge + [0, CHAIR_H - visible, 0])


def floor_dist(p):
    return float(np.hypot(*(p.pos - camera_center(CAL))[[0, 2]]))


def place(mask, *known, **track):
    return place_object(measure(mask, CAL), CAL, *known, **track)


def blobs(*rects):
    m = np.zeros((720, 1280), bool)
    for y0, y1, x0, x1 in rects:
        m[y0:y1, x0:x1] = True
    return m


def test_whole_chair_uses_floor_contact_and_learns_its_profile():
    p = place(chair_mask(3.0))
    assert floor_dist(p) == pytest.approx(3.0, abs=0.05) and p.approx is False
    assert p.sample.shape == (50,)
    assert p.sample[5] == pytest.approx(0.45, abs=0.03) and p.sample[-1] == pytest.approx(0.62, abs=0.04)


@pytest.mark.parametrize("d", [2.0, 3.0, 4.0])
@pytest.mark.parametrize("visible", [0.3, 0.5, 0.7])
def test_blocked_chair_is_placed_by_its_visible_width(d, visible):
    learned = place(chair_mask(3.0)).sample
    p = place(chair_mask(d, visible), learned, near=d * 1.1, anchor=(d, 0.62))
    assert floor_dist(p) == pytest.approx(d, abs=0.15) and p.sample is None and p.approx is False


@pytest.mark.parametrize("d", [2.0, 3.0, 4.0])
@pytest.mark.parametrize("visible", [0.3, 0.6])
def test_a_round_topped_plant_is_placed_by_its_visible_part(d, visible):
    def plant(d, below=None):
        edge = _line_of_sight(d)
        a, b = np.meshgrid(np.linspace(0, np.pi, 25), np.linspace(0, 2 * np.pi, 40))
        crown = np.c_[(np.sin(a) * np.cos(b)).ravel(), np.cos(a).ravel(), (np.sin(a) * np.sin(b)).ravel()] * 0.3
        u = edge / d
        return outline([crown + edge + u * 0.15 + [0, 0.7, 0], _box(edge + u * 0.15, u, 0.3, 0.0, 0.5)], CAL,
                       None if below is None else edge + [0, below, 0])
    m = plant(d, 1.0 - visible)
    m[np.flatnonzero(m.any(1))[0] - 1, m[np.flatnonzero(m.any(1))[0]].argmax()] = True  # one pixel on top
    p = place(m, place(plant(3.0)).sample, near=d * 1.1, anchor=(d, 0.6))
    assert floor_dist(p) == pytest.approx(d, abs=0.1 * d) and p.sample is None


def test_a_shape_that_fits_at_any_distance_says_so():
    edge = _line_of_sight(3.0)  # a cone: every part of it looks like a smaller cone closer by
    cone = [np.vstack([_box(edge, edge / 3, 0.02, 1.0, 1.0), _box(edge, edge / 3, 0.8, 0.0, 0.0)])]
    learned = place(outline(cone, CAL)).sample
    cut = replace(measure(outline(cone, CAL, edge + [0, 0.4, 0]), CAL), cut_bottom=True)
    p = place_object(cut, CAL, learned, near=2.5)
    assert p.sample is None and p.approx is True
    assert abs(floor_dist(p) - 2.6) < 2 * np.sqrt(np.linalg.eigvalsh(p.cov)[-1])


def test_blocked_chair_never_seen_whole_keeps_the_floor_rule():
    assert place(chair_mask(3.0, 0.5)).sample is not None   # can't be told apart: known limit in the spec


def test_outline_cut_by_the_image_bottom_is_direction_only_until_learned():
    p = place(chair_mask(1.3))
    assert p.approx is True and p.sample is None and np.linalg.eigvalsh(p.cov)[-1] == pytest.approx(100.0, rel=0.05)
    learned = place(chair_mask(3.0)).sample
    assert floor_dist(place(chair_mask(1.3), learned, near=1.4)) == pytest.approx(1.3, abs=0.20)


def test_cut_at_the_side_gives_no_sample():
    m = chair_mask(3.0)
    m = np.roll(m, -int(np.flatnonzero(m.any(0))[0]), axis=1)
    assert place(m).sample is None


@pytest.mark.parametrize("mask", [blobs(), blobs((500, 501, 600, 640)), blobs((450, 480, 300, 340), (520, 560, 700, 760)),
                                  blobs((100, 101, 600, 640)), blobs((0, 720, 0, 1280))])
def test_odd_outlines_never_crash_or_give_nan(mask):
    p = place(mask, np.full(50, 0.5), near=3.0, anchor=(2.0, 0.5))
    assert p is None or (np.isfinite(p.pos).all() and np.isfinite(p.cov).all())

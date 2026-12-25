import json
from pathlib import Path

import numpy as np
import pytest

from eagleeye.geometry import pixel_to_ground, project_house
from eagleeye.placement_sim import CASES, body_joints, missed, run_case, sim_calib

BASELINE = json.loads((Path(__file__).parent / "data" / "placement_baseline.json").read_text())
VISIBLE = ["stand", "chair", "chair_turn"]


def test_body_joints_heights():
    j = body_joints("stand", 1.80, 0.3, 3.0)
    assert j.shape == (24, 3)
    assert np.allclose(j[[7, 8], 1], 0.08) and j[0, 1] == pytest.approx(0.99) and j[15, 1] == pytest.approx(1.656)
    assert np.allclose(j[0, [0, 2]], [0.3, 3.0])
    assert body_joints("sit", 1.80, 0.3, 3.0)[0, 1] == pytest.approx(0.50)


def test_projection_matches_the_floor_ray():
    c = sim_calib()
    p = np.array([0.3, 0.0, 3.0])
    assert np.allclose(pixel_to_ground(project_house(p[None], c)[0], c.K, c.D, c.rvec, c.tvec, 0.0), p, atol=1e-6)


def test_every_case_runs_and_is_repeatable():
    for name in CASES:
        r = run_case(name, 3.0)
        assert np.isfinite([r["median"], r["p90"]]).all() and r["boxes"] >= 1, name
    assert run_case("chair", 3.0) == run_case("chair", 3.0)


@pytest.mark.parametrize("name", VISIBLE)
def test_visible_cases_stay_as_good_as_the_baseline(name):
    assert run_case(name, 3.0)["median"] <= BASELINE[f"{name}@3"]["median"] + 0.05


@pytest.mark.parametrize("name", ["stand_blocked", "sit_blocked", "chair_cut", "chair_blocked"])
def test_hidden_cases_meet_the_target(name):
    r = run_case(name, 3.0)
    assert r["median"] < 0.30 and r["boxes"] == 1


def test_feet_up_person_is_not_dragged():
    assert run_case("sit_feet_up", 3.0)["median"] < 0.30


def test_keypoint_fallback_still_runs():
    assert np.isfinite(run_case("stand", 3.0, bodies=False)["median"])


def test_check_reports_only_missed_targets():
    ok = {"median": 0.1, "p90": 0.1, "boxes": 1, "whole": True}
    rows = {f"{name}@{d:g}": dict(ok) for name in CASES for d in (2.0, 3.0, 4.0)}
    assert missed(rows, None) == []
    rows["chair_blocked@4"]["boxes"] = 2
    assert [m.split()[0] for m in missed(rows, None)] == ["chair_blocked@4"]
    rows["chair_blocked@4"]["boxes"] = 1
    rows["chair_uncover@3"] = dict(rows["chair@3"], median=rows["chair@3"]["median"] + 0.06)
    assert [m.split()[0] for m in missed(rows, None)] == ["chair_uncover@3"]
    del rows["chair_uncover@3"]
    rows["chair_cut@3"]["median"] = 0.5
    rows["chair_blocked@2"].update(median=1.5, whole=False)  # never seen whole: the target doesn't apply
    assert [m.split()[0] for m in missed(rows, None)] == ["chair_cut@3"]
    assert [m.split()[0] for m in missed(rows, {"stand@2": {"median": 0.01}})] == ["stand@2", "chair_cut@3"]

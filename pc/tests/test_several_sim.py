import pytest

from eagleeye.several_sim import CASES, mean_of, missed, run_ahead, run_case, run_finding


@pytest.mark.parametrize("name", CASES)
def test_case_meets_its_targets(name):
    assert missed({name: mean_of([run_case(name, s) for s in range(3)])}) == []


def test_runs_are_repeatable():
    assert run_case("two", 1) == run_case("two", 1)


def test_ignoring_the_delay_is_noticed():  # the simulator must be able to fail
    assert run_case("two", 0, know_delay=False)["twice"] > 0.2


def test_missed_names_the_case_and_the_target():
    row = {"median": 0.5, "p95": 1.0, "twice": 0.0, "merged": 0.0, "renumbered": 0.0}
    assert missed({"two": row}) == ["two median 0.50, target 0.12"]


def test_boxes_keep_up():
    assert missed({"ahead": mean_of([run_ahead(s) for s in range(4)])}) == []


def test_the_delay_is_found_from_the_wearer_only():
    for seed in range(3):
        after, off = run_finding(seed, 0.6)
        assert after <= 30 and off <= 0.15 and run_finding(seed, 0.6, wearer=False) is None

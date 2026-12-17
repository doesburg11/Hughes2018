"""The registered analysis of the long Cleanup run."""

import json
import sys

import numpy as np
import pytest

import analyze_cleanup_run as analysis
from analyze_cleanup_run import ARMS, SEEDS, mann_whitney_p, passes_size_bar, read_curve, score


def _line(i, trained, value):
    return f"iter {i:4d}  steps={trained + 5}.0  trained={trained}  plain_return_mean={value}  episode_return_mean=1.0  per_agent={{}}"


HEADER = "=== Training cleanup / baseline / IMPALA ==="


def test_read_curve_drops_what_a_crashed_process_did_after_its_last_checkpoint(tmp_path):
    log = tmp_path / "x.log"
    lines = [
        HEADER,
        _line(0, 100, 1.0),
        _line(1, 110, 99.0),  # lost: the newest checkpoint was at 100
        HEADER,  # this process died before its first iteration
        "Resumed from /a/baseline_seed100/steps_000000100",
        HEADER,
        "Resumed from /a/baseline_seed100/steps_000000100",
        _line(0, 120, "nan"),
        _line(1, 200, -4.5),
    ]
    log.write_text("\n".join(lines))
    curve = read_curve(log)
    assert curve[:, 0].tolist() == [100, 120, 200]
    np.testing.assert_array_equal(curve[:, 1], [1.0, np.nan, -4.5])


def test_read_curve_starts_over_when_there_was_no_checkpoint(tmp_path):
    log = tmp_path / "x.log"
    log.write_text("\n".join([HEADER, _line(0, 100, 1.0), _line(1, 200, 2.0), HEADER, _line(0, 150, 3.0)]))
    assert read_curve(log).tolist() == [[150, 3.0]]


def test_score_averages_the_last_tenth_and_skips_empty_iterations():
    curve = np.array([[850, 99.0], [900, 99.0], [920, 1.0], [950, np.nan], [1000, 3.0], [1040, 99.0]])
    assert score(curve, at=1000) == 2.0
    assert np.isnan(score(curve, at=1100))  # not there yet


def test_mann_whitney_p_known_values():
    assert mann_whitney_p([4, 5, 6], [1, 2, 3]) == pytest.approx(1 / 20)
    assert mann_whitney_p([1, 2, 3], [4, 5, 6]) == 1.0
    assert mann_whitney_p([7, 8, 9, 10, 11, 12], [1, 2, 3, 4, 5, 6]) == pytest.approx(1 / 924)
    assert mann_whitney_p([1, 1], [1, 1]) == 1.0


def test_size_bar_is_not_met_by_only_losing_less():
    assert not passes_size_bar(guilt=-40, base=-100)
    assert not passes_size_bar(guilt=49, base=-100)
    assert passes_size_bar(guilt=50, base=-100)
    assert passes_size_bar(guilt=200, base=100)
    assert not passes_size_bar(guilt=199, base=100)  # not twice
    assert not passes_size_bar(guilt=60, base=20)  # not 50 more


def _run_dir(tmp_path, returns, replayed):
    """Twelve runs of 1,000 steps; every run in an arm gets that arm's value plus a small seed offset."""
    for arm in ARMS:
        for k, seed in enumerate(SEEDS):
            text = "\n".join([HEADER, _line(0, 960, returns[arm] + k), _line(1, 1000, returns[arm] + k)])
            (tmp_path / f"{arm}_seed{seed}.log").write_text(text)
    rows = [
        {"condition": arm, "seed": seed, "fines": 0, "plain_return": 0, "penalised_return": 0}
        | {m: v + k for m, v in replayed[arm].items()}
        for arm in ARMS
        for k, seed in enumerate(SEEDS)
    ]
    (tmp_path / "replay.json").write_text(json.dumps(rows))


def _verdict(tmp_path, capsys, monkeypatch, check="final"):
    monkeypatch.setattr(sys, "argv", ["x", check, "--run-dir", str(tmp_path), "--at", "1000"])
    code = 0
    try:
        analysis.main()
    except SystemExit as e:
        code = e.code
    return code, capsys.readouterr().out.strip().splitlines()[-1]


LOW, HIGH = {"waste_cleared": 100, "apples_eaten": 100}, {"waste_cleared": 200, "apples_eaten": 200}


@pytest.mark.parametrize(
    ("base", "guilt", "base_replay", "guilt_replay", "verdict"),
    [
        (100, 600, LOW, HIGH, "REPRODUCED"),
        (-100, -40, LOW, HIGH, "NOT REPRODUCED"),  # T2: only loses less
        (100, 600, LOW, {**HIGH, "waste_cleared": 100}, "NOT REPRODUCED"),  # T3: no more cleaning
        (100, 600, LOW, {**HIGH, "apples_eaten": 100}, "NOT REPRODUCED"),  # T3: no more apples
        (1100, 2300, LOW, HIGH, "VOID"),
    ],
)
def test_final_verdict(tmp_path, capsys, monkeypatch, base, guilt, base_replay, guilt_replay, verdict):
    _run_dir(tmp_path, dict(zip(ARMS, (base, guilt))), dict(zip(ARMS, (base_replay, guilt_replay))))
    assert _verdict(tmp_path, capsys, monkeypatch) == (0, f"VERDICT: {verdict}")


def test_halfway_check_stops_only_when_guilt_is_not_ahead(tmp_path, capsys, monkeypatch):
    _run_dir(tmp_path, dict(zip(ARMS, (10, 10))), dict(zip(ARMS, (LOW, LOW))))
    assert _verdict(tmp_path, capsys, monkeypatch, "halfway")[0] == analysis.STOP_EXIT_CODE
    assert _verdict(tmp_path, capsys, monkeypatch, "scores")[0] == 0
    _run_dir(tmp_path, dict(zip(ARMS, (10, 11))), dict(zip(ARMS, (LOW, LOW))))
    assert _verdict(tmp_path, capsys, monkeypatch, "halfway")[0] == 0

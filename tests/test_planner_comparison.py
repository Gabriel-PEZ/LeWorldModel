import math
from types import SimpleNamespace

import numpy as np
import pytest

from leworldmodel.experiments.planner_comparison import (
    paired_outcomes,
    summary_row,
    validate_result,
)


def comparison():
    pairs = SimpleNamespace(
        selected_rows=np.array([17, 32]),
        episodes=np.array([5, 8]),
        start_steps=np.array([2, 9]),
    )
    data = {
        "successes": [True, False],
        "episodes": [
            {"selected_row": 17, "episode": 5, "start_step": 2, "success": True, "time_seconds": 1.0},
            {"selected_row": 32, "episode": 8, "start_step": 9, "success": False, "time_seconds": 3.0},
        ],
        "time_seconds": 4.5,
    }
    return data, pairs


def test_validate_result_accepts_ordered_tasks():
    data, pairs = comparison()
    validate_result(data, pairs, n_eval=2)


def test_validate_result_rejects_reordered_tasks():
    data, pairs = comparison()
    data["episodes"].reverse()
    data["successes"].reverse()

    with pytest.raises(ValueError, match="Evaluation tasks or ordering differ"):
        validate_result(data, pairs, n_eval=2)


def test_validate_result_rejects_incomplete_results():
    for field in ("successes", "episodes"):
        data, pairs = comparison()
        data[field].pop()

        with pytest.raises(ValueError, match="Incomplete evaluation"):
            validate_result(data, pairs, n_eval=2)


def test_validate_result_rejects_inconsistent_success():
    data, pairs = comparison()
    data["episodes"][0]["success"] = False

    with pytest.raises(ValueError, match="Invalid outcome or timing diagnostics"):
        validate_result(data, pairs, n_eval=2)


def test_validate_result_rejects_unexpected_ess():
    data, pairs = comparison()
    data["episodes"][0]["mppi_ess"] = [5.0]

    with pytest.raises(ValueError, match="Invalid outcome or timing diagnostics"):
        validate_result(data, pairs, n_eval=2)


def test_validate_result_rejects_negative_and_nonfinite_timings():
    data, pairs = comparison()
    for seconds in (-1.0, math.nan, math.inf):
        data["episodes"][0]["time_seconds"] = seconds

        with pytest.raises(ValueError, match="Invalid episode runtime"):
            validate_result(data, pairs, n_eval=2)


def test_summary_row_reports_metrics_in_csv_field_order():
    data, _ = comparison()
    summary = summary_row("cem", data, n_eval=2)
    expected = {
        "planner": "cem",
        "n_eval": 2,
        "successes": 1,
        "success_rate": 50.0,
        "mean_seconds": 2.0,
        "std_seconds": pytest.approx(math.sqrt(2)),
        "total_seconds": 4.5,
    }
    assert summary == expected
    assert list(summary) == list(expected)


def test_paired_outcomes_count_all_four_cases_in_csv_field_order():
    cem_ok = np.array([True] * 3 + [False] * 7)
    mppi_ok = np.array([True, False, False] + [True] * 3 + [False] * 4)
    expected = {"both_success": 1, "cem_only": 2, "mppi_only": 3, "both_fail": 4}

    counts = paired_outcomes(cem_ok, mppi_ok)
    assert counts == expected
    assert list(counts) == list(expected)

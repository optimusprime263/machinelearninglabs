"""Retraining policy: 3 days of drift alerts in a row, or accuracy more than 5 points down."""
import json

import pytest

from service.policy import daily_alerts, retrain_decision


@pytest.mark.parametrize("days, retrain", [
    ([True, True, True], True),
    ([False, True, True, True], True),
    ([True, True], False),
    ([True, True, False], False),
    ([True, False, True], False),
    ([], False),
])
def test_drift_days(days, retrain):
    assert retrain_decision(days)[0] is retrain


@pytest.mark.parametrize("accuracy, retrain", [
    (0.9230, False),
    (0.8800, False),
    (0.8740, False),
    (0.8720, True),
    (0.8000, True),
])
def test_accuracy_drop(accuracy, retrain):
    assert retrain_decision([False], accuracy_now=accuracy)[0] is retrain


def test_daily_alerts_reads_alert_file(tmp_path):
    path = tmp_path / "alerts.jsonl"
    rows = [{"time": "2026-12-01T10:00:00+00:00", "alert": True},
            {"time": "2026-12-01T18:00:00+00:00", "alert": True},
            {"time": "2026-12-02T09:00:00+00:00", "alert": True}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert daily_alerts(path) == {"2026-12-01": True, "2026-12-02": True}
    assert daily_alerts(tmp_path / "missing.jsonl") == {}

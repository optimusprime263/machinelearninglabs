"""Logging and drift detection."""
import json
import threading

import numpy as np
import pytest

from service.app import ARTIFACTS
from service.monitoring import (MIN_REQUESTS, RequestLogger, check_drift, load_reference, psi,
                                recent_values, run_check)


@pytest.fixture(scope="module")
def reference():
    return load_reference(ARTIFACTS / "reference.json")


@pytest.fixture(scope="module")
def test_means(test_set):
    images, _ = test_set
    return (images.astype(np.float64) / 255.0).mean(axis=(1, 2))


def test_reference_bins_hold_a_tenth_each(reference):
    assert len(reference["psi_edges"]) == 9
    assert np.allclose(reference["psi_proportions"], 0.1, atol=0.01)
    assert psi(reference["sample"], reference["psi_edges"], reference["psi_proportions"]) < 0.01


def test_no_alert_on_normal_test_images(reference, test_means):
    result = check_drift(test_means[:500], reference)
    assert result["alert"] is False, result["reasons"]
    assert result["ks_p_value"] >= 0.01 and result["psi"] <= 0.2


def test_alert_on_brighter_images(reference, test_means):
    result = check_drift(np.clip(test_means[:500] + 0.2, 0, 1), reference)
    assert result["alert"] is True
    assert result["ks_p_value"] < 0.01 and result["psi"] > 0.2


def test_no_verdict_with_too_few_requests(reference, test_means):
    result = check_drift(test_means[: MIN_REQUESTS - 1] + 0.5, reference)
    assert result["alert"] is False


def test_logger_writes_one_valid_line_per_request_from_many_threads(tmp_path):
    logger = RequestLogger(tmp_path / "requests.jsonl")
    threads = [threading.Thread(target=lambda t=t: [logger.write({"status": 200, "thread": t, "i": i})
                                                     for i in range(50)]) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = (tmp_path / "requests.jsonl").read_text().splitlines()
    assert len(lines) == 400
    assert all("time" in json.loads(line) for line in lines)


def test_run_check_writes_alert_file(tmp_path, reference, test_means):
    logger = RequestLogger(tmp_path / "requests.jsonl")
    for m in test_means[:300]:
        logger.write({"status": 200, "mean_pixel": float(m)})
    assert run_check(tmp_path, reference)["alert"] is False
    assert not (tmp_path / "alerts.jsonl").exists()
    for m in test_means[:500]:
        logger.write({"status": 200, "mean_pixel": float(min(m + 0.2, 1.0))})
    assert len(recent_values(tmp_path / "requests.jsonl", 500)) == 500
    assert run_check(tmp_path, reference)["alert"] is True
    assert len((tmp_path / "alerts.jsonl").read_text().splitlines()) == 1

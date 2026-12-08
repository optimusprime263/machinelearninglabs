"""API tests with FastAPI's TestClient: the real app, the real model, a temporary log folder."""
import json

import pytest


def image(value=0.5):
    return [[value] * 28 for _ in range(28)]


def read_log(client):
    path = client.log_dir / "requests.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_health(client, meta):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model_version"] == meta["weights_sha256"][:12]


def test_predict_returns_10_probabilities(client, test_set, meta):
    images, labels = test_set
    r = client.post("/predict", json={"image": (images[0] / 255.0).tolist()})
    assert r.status_code == 200
    body = r.json()
    assert len(body["probabilities"]) == 10
    assert abs(sum(body["probabilities"]) - 1) < 1e-5
    assert 0 <= body["prediction"] <= 9
    assert body["confidence"] == max(body["probabilities"])
    assert body["label"] == meta["classes"][body["prediction"]]


def test_predict_is_correct_on_known_images(client, test_set):
    images, labels = test_set
    right = sum(client.post("/predict", json={"image": (images[i] / 255.0).tolist()}).json()["prediction"]
                == int(labels[i]) for i in range(20))
    assert right >= 17


@pytest.mark.parametrize("payload, message", [
    ({"image": [[0.5] * 28 for _ in range(27)]}, "28 rows"),
    ({"image": [[0.5] * 28 for _ in range(28)] + [[0.5] * 28]}, "28 rows"),
    ({"image": [[0.5] * 20 for _ in range(28)]}, "row 0 must have 28 values"),
    ({"image": [[300.0] * 28 for _ in range(28)]}, r"[0, 1]"),
    ({"image": [[-1.0] * 28 for _ in range(28)]}, r"[0, 1]"),
    ({"image": [["x"] * 28 for _ in range(28)]}, "numbers"),
    ({"pixels": image()}, "image"),
    ({}, "image"),
])
def test_bad_input_gives_400_with_reason(client, payload, message):
    r = client.post("/predict", json=payload)
    assert r.status_code == 400
    assert message in r.json()["detail"]


def test_body_that_is_not_json_gives_400(client):
    r = client.post("/predict", content=b"not json", headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_every_request_is_logged(client, test_set):
    images, _ = test_set
    client.post("/predict", json={"image": (images[1] / 255.0).tolist()})
    client.post("/predict", json={"image": image(2.0)})
    ok, bad = read_log(client)
    for key in ("time", "input_hash", "prediction", "confidence", "latency_ms", "mean_pixel"):
        assert key in ok
    assert ok["status"] == 200 and len(ok["input_hash"]) == 64 and ok["latency_ms"] > 0
    assert bad["status"] == 400 and "[0, 1]" in bad["error"]


def test_drift_needs_enough_requests(client):
    client.post("/predict", json={"image": image(0.3)})
    r = client.get("/drift")
    assert r.status_code == 200
    assert r.json()["alert"] is False and r.json()["n"] == 1

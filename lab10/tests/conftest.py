import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


@pytest.fixture(scope="session")
def meta():
    return json.loads((ARTIFACTS / "model_meta.json").read_text())


@pytest.fixture(scope="session")
def test_set():
    """The fixed 1000 Fashion-MNIST test images: uint8 (1000, 28, 28), labels (1000,)."""
    data = np.load(ARTIFACTS / "test_1000.npz")
    return data["images"], data["labels"]


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The real app with its startup (model load) run, logging into a temporary folder."""
    monkeypatch.setenv("LAB10_LOG_DIR", str(tmp_path))
    from service.app import app
    with TestClient(app) as c:
        c.log_dir = tmp_path
        yield c

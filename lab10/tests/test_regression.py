"""Regression gate: the served model on the fixed 1000 test images must stay within 2 points of Lab 8."""
import hashlib

import numpy as np
import torch

from service.app import ARTIFACTS
from service.model import load_model
from service.preprocessing import to_batch


def test_threshold_is_lab8_accuracy_minus_2_points(meta):
    assert meta["lab8_test_accuracy_10000"] == 0.9230
    assert abs(meta["regression_threshold"] - (0.9230 - 0.02)) < 1e-9


def test_fixed_test_set_did_not_change(test_set, meta):
    images, labels = test_set
    digest = hashlib.sha256((ARTIFACTS / "test_1000.npz").read_bytes()).hexdigest()
    assert images.shape == (1000, 28, 28) and labels.shape == (1000,)
    assert digest == meta["test_1000_sha256"]


def test_weights_did_not_change(meta):
    digest = hashlib.sha256((ARTIFACTS / meta["weights_file"]).read_bytes()).hexdigest()
    assert digest == meta["weights_sha256"]


def test_accuracy_on_fixed_1000_images(test_set, meta):
    images, labels = test_set
    model = load_model(ARTIFACTS / meta["weights_file"])
    with torch.inference_mode():
        pred = model(to_batch(images.astype(np.float32) / 255.0)).argmax(1).numpy()
    accuracy = float((pred == labels).mean())
    print(f"accuracy on the fixed 1000 images: {accuracy:.4f}, threshold {meta['regression_threshold']:.4f}")
    assert accuracy >= meta["regression_threshold"]

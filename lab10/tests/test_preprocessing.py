"""Unit tests of the input schema and the preprocessing."""
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from service.preprocessing import MEAN, STD, InputError, input_hash, to_batch, validate_image


def image(value=0.5):
    return [[value] * 28 for _ in range(28)]


def test_valid_image_becomes_float32_28x28():
    x = validate_image(image(0.25))
    assert x.shape == (28, 28) and x.dtype == np.float32
    assert float(x[0, 0]) == 0.25


def test_bounds_are_allowed():
    img = image(0.0)
    img[0][0] = 1.0
    validate_image(img)


@pytest.mark.parametrize("bad, message", [
    ([[0.5] * 28 for _ in range(27)], "28 rows"),
    ([[0.5] * 28 for _ in range(29)], "28 rows"),
    ([[0.5] * 27] + [[0.5] * 28 for _ in range(27)], "row 0 must have 28 values"),
    ("not an image", "28 rows"),
    ([0.5] * 28, "row 0 must have 28 values"),
])
def test_wrong_shape_is_rejected(bad, message):
    with pytest.raises(InputError, match=message):
        validate_image(bad)


@pytest.mark.parametrize("value, message", [
    (1.5, r"\[0, 1\]"),
    (-0.1, r"\[0, 1\]"),
    (255.0, r"\[0, 1\]"),
    (float("nan"), "finite"),
    (float("inf"), "finite"),
    ("abc", "numbers"),
])
def test_wrong_values_are_rejected(value, message):
    img = image(0.5)
    img[3][7] = value
    with pytest.raises(InputError, match=message):
        validate_image(img)


def test_to_batch_shapes():
    assert to_batch(np.zeros((28, 28), np.float32)).shape == (1, 1, 28, 28)
    assert to_batch(np.zeros((5, 28, 28), np.float32)).shape == (5, 1, 28, 28)


def test_to_batch_applies_training_normalisation():
    x = to_batch(np.array(image(0.0), np.float32))
    assert torch.allclose(x, torch.full_like(x, -MEAN / STD))
    x = to_batch(np.array(image(MEAN), np.float32))
    assert torch.allclose(x, torch.zeros_like(x), atol=1e-6)


def test_serving_normalisation_matches_training_code():
    """Guards against training/serving skew: the constants must equal the ones Lab 8 trained with."""
    src = (Path(__file__).resolve().parents[2] / "lab08" / "src" / "lab8.py").read_text()
    mean, std = re.search(r"Normalize\(\(([\d.]+),\), \(([\d.]+),\)\)", src).groups()
    assert (float(mean), float(std)) == (MEAN, STD)


def test_input_hash_is_stable_and_distinguishes_inputs():
    a, b = np.array(image(0.5), np.float32), np.array(image(0.5), np.float32)
    assert input_hash(a) == input_hash(b)
    b[0, 0] = 0.51
    assert input_hash(a) != input_hash(b)
    assert len(input_hash(a)) == 64

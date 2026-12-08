"""Input schema and preprocessing.

Input: one grayscale image, 28 x 28 float32 pixel values already scaled to [0, 1]
(pixel / 255). The service then applies the training normalisation of Labs 6-8,
(x - 0.2860) / 0.3530, so the client never needs to know it.
"""
import hashlib

import numpy as np
import torch

SHAPE = (28, 28)
MEAN, STD = 0.5, 0.5  # deliberate fault for the failing CI run: not the training normalisation


class InputError(ValueError):
    """The request's image does not match the schema; the message is sent back with a 400."""


def validate_image(image) -> np.ndarray:
    """A list of 28 lists of 28 numbers in [0, 1] -> float32 array (28, 28), else InputError."""
    if not isinstance(image, (list, tuple, np.ndarray)) or len(image) != SHAPE[0]:
        n = len(image) if isinstance(image, (list, tuple, np.ndarray)) else "not a list"
        raise InputError(f"image must have {SHAPE[0]} rows of {SHAPE[1]} values, got {n} rows")
    for i, row in enumerate(image):
        if not isinstance(row, (list, tuple, np.ndarray)) or len(row) != SHAPE[1]:
            n = len(row) if isinstance(row, (list, tuple, np.ndarray)) else "not a list"
            raise InputError(f"row {i} must have {SHAPE[1]} values, got {n}")
    try:
        x = np.asarray(image, dtype=np.float32)
    except (TypeError, ValueError):
        raise InputError("image values must be numbers") from None
    if not np.isfinite(x).all():
        raise InputError("image values must be finite (no NaN or infinity)")
    lo, hi = float(x.min()), float(x.max())
    if lo < 0.0 or hi > 1.0:
        raise InputError(f"image values must be in [0, 1] (pixel / 255), got min {lo:.4g}, max {hi:.4g}")
    return x


def to_batch(images: np.ndarray) -> torch.Tensor:
    """(28, 28) or (n, 28, 28) float32 in [0, 1] -> normalised tensor (n, 1, 28, 28)."""
    x = torch.from_numpy(np.ascontiguousarray(images, dtype=np.float32))
    if x.dim() == 2:
        x = x.unsqueeze(0)
    return ((x - MEAN) / STD).unsqueeze(1)


def input_hash(image: np.ndarray) -> str:
    """SHA-256 of the image's float32 bytes: the same input always gives the same hash."""
    return hashlib.sha256(np.ascontiguousarray(image, dtype=np.float32).tobytes()).hexdigest()

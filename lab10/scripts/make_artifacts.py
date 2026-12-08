"""Lab 10: build the files the service, the tests and CI need (run once, from the repository root).

python lab10/scripts/make_artifacts.py

Needs the Lab 7 weights in data/lab07/ and Fashion-MNIST in data/FashionMNIST/ (both not
committed). Writes to lab10/artifacts/, which IS committed, so that CI can run without data/:
- model.pt: the final model, the pruned Lab 7 CNN (Lab 8: 92.30 % on the 10,000 test images);
- test_1000.npz: 1,000 fixed test images (seed 42) as uint8 with their labels, for the regression test;
- reference.json: the training inputs' distribution for drift detection (mean brightness per image);
- model_meta.json: hashes, schema, accuracy and the regression threshold.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import random_split
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[2]
LAB10 = ROOT / "lab10"
ART = LAB10 / "artifacts"
sys.path.insert(0, str(LAB10))
from service.model import CLASSES, load_model  # noqa: E402
from service.preprocessing import MEAN, STD, to_batch  # noqa: E402

SEED = 42
LAB8_ACCURACY = 0.9230           # lab08/results/variants.csv, "pruned (fp32)"
THRESHOLD = round(LAB8_ACCURACY - 0.02, 4)
REFERENCE_SAMPLE = 5000          # training images kept for the KS test


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ART.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "data" / "lab07" / "structured_0.5.pt", ART / "model.pt")

    # the same 55,000 training images as in Labs 7 and 8 (random_split with seed 42)
    train_full = datasets.FashionMNIST(ROOT / "data", train=True, download=False)
    test = datasets.FashionMNIST(ROOT / "data", train=False, download=False)
    train, _ = random_split(range(60000), [55000, 5000], generator=torch.Generator().manual_seed(SEED))
    train_pixels = train_full.data[list(train.indices)].numpy().astype(np.float32) / 255.0
    brightness = train_pixels.reshape(len(train_pixels), -1).mean(1)

    # fixed regression set: 1,000 test images chosen once with seed 42
    pick = torch.randperm(10000, generator=torch.Generator().manual_seed(SEED))[:1000].numpy()
    images = test.data.numpy()[pick]
    labels = test.targets.numpy()[pick]
    np.savez_compressed(ART / "test_1000.npz", images=images, labels=labels, indices=pick)

    # drift reference: a fixed sample of per-image brightness, and decile bins for PSI
    rng = np.random.default_rng(SEED)
    sample = rng.choice(brightness, REFERENCE_SAMPLE, replace=False)
    edges = np.quantile(brightness, np.linspace(0, 1, 11))[1:-1]
    counts = np.histogram(brightness, bins=np.concatenate([[-np.inf], edges, [np.inf]]))[0]
    reference = {
        "feature": "mean pixel value of the image (0-1)",
        "source": "Fashion-MNIST training split, 55,000 images (seed 42, as in Labs 7-8)",
        "mean": float(brightness.mean()), "std": float(brightness.std()),
        "sample": [round(float(v), 6) for v in sample],
        "psi_edges": [float(v) for v in edges],
        "psi_proportions": [float(c / counts.sum()) for c in counts],
    }
    (ART / "reference.json").write_text(json.dumps(reference))

    model = load_model(ART / "model.pt")
    with torch.inference_mode():
        pred = model(to_batch(images.astype(np.float32) / 255.0)).argmax(1).numpy()
    acc_1000 = float((pred == labels).mean())
    meta = {
        "model": "pruned Lab 7 CNN: conv 1->16, conv 16->32, linear 1568->320, linear 320->10",
        "weights_file": "model.pt", "weights_sha256": sha256(ART / "model.pt"),
        "parameters": sum(p.numel() for p in model.parameters()),
        "input_schema": "image: 28 x 28 list of lists of float32 pixel values in [0, 1] (pixel / 255), grayscale",
        "preprocessing": f"(x - {MEAN}) / {STD}, the training normalisation of Labs 6-8",
        "output_schema": "probabilities: 10 floats summing to 1, in class order",
        "classes": CLASSES,
        "lab8_test_accuracy_10000": LAB8_ACCURACY,
        "regression_threshold": THRESHOLD,
        "accuracy_test_1000": acc_1000,
        "test_1000_sha256": sha256(ART / "test_1000.npz"),
    }
    (ART / "model_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "classes"}, indent=2))


if __name__ == "__main__":
    main()

"""Offline latency of the served model, Lab 9 protocol, as the baseline for the load test.

Run from lab10/:  python scripts/offline_latency.py
Same timing method as Lab 9 (perf_counter around one call, warm-up calls not recorded),
on the fixed 1000 test images, one image per call, with 1000 recorded calls instead of 100
so that p99 rests on 10 samples rather than 1. Two paths:
- model: forward pass on an already prepared tensor (what Lab 8 and Lab 9 measured);
- handler: what /predict does inside the server: validate the 28 x 28 list, normalise,
  forward, softmax, input hash. No HTTP, no JSON.
Both with 1 torch thread (as the server runs) and with the default thread count.
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

LAB10 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB10))
from service.model import load_model  # noqa: E402
from service.preprocessing import input_hash, to_batch, validate_image  # noqa: E402

WARMUP, REPS = 10, 1000


def time_calls(fn, inputs):
    for i in range(WARMUP):
        fn(inputs[i % len(inputs)])
    out = np.empty(REPS)
    for i in range(REPS):
        x = inputs[i % len(inputs)]
        start = time.perf_counter()
        fn(x)
        out[i] = time.perf_counter() - start
    return out * 1000


def stats(ms):
    return {"p50_ms": round(float(np.percentile(ms, 50)), 4), "p95_ms": round(float(np.percentile(ms, 95)), 4),
            "p99_ms": round(float(np.percentile(ms, 99)), 4), "mean_ms": round(float(ms.mean()), 4)}


def main():
    meta = json.loads((LAB10 / "artifacts" / "model_meta.json").read_text())
    model = load_model(LAB10 / "artifacts" / meta["weights_file"])
    images = np.load(LAB10 / "artifacts" / "test_1000.npz")["images"].astype(np.float32) / 255.0
    tensors = [to_batch(x) for x in images]
    lists = [x.tolist() for x in images]

    def forward(x):
        with torch.inference_mode():
            model(x)

    def handler(image):
        x = validate_image(image)
        with torch.inference_mode():
            probs = torch.softmax(model(to_batch(x)), dim=1)[0]
        int(probs.argmax()), input_hash(x), float(x.mean())

    default_threads = torch.get_num_threads()
    rows = []
    for threads in (1, default_threads):
        torch.set_num_threads(threads)
        rows.append({"path": "model", "threads": threads, **stats(time_calls(forward, tensors))})
        rows.append({"path": "handler", "threads": threads, **stats(time_calls(handler, lists))})
    torch.set_num_threads(default_threads)
    out = {"protocol": f"{WARMUP} warm-up + {REPS} recorded calls, batch 1, fixed 1000 test images",
           "python": platform.python_version(), "torch": torch.__version__,
           "default_threads": default_threads, "rows": rows}
    (LAB10 / "results" / "offline_latency.json").write_text(json.dumps(out, indent=2))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()

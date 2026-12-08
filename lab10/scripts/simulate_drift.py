"""Drift demonstration: normal traffic, then shifted traffic, through the real service.

Run from lab10/:  python scripts/simulate_drift.py
1. Starts the app in-process (TestClient, model loaded at startup) with logs in lab10/logs.
2. Sends test images 0-499 unchanged, then asks GET /drift: expected no alert.
3. Sends test images 500-999 made brighter (+0.2, clipped to 1), as if a new camera or a
   different background reached the service; GET /drift again: expected alert. The alert
   goes to logs/alerts.jsonl and, as a WARNING line, to logs/drift_demo.log.
4. Sweeps the size of the shift offline (no HTTP) to show where KS and PSI start to fire and
   what the shift does to accuracy, which the service itself cannot see without labels.
5. Applies the retraining policy to a simulated week: drift starts on day 3.
Writes results/drift_demo.json.
"""
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch

LAB10 = Path(__file__).resolve().parents[1]
LOGS = LAB10 / "logs"
sys.path.insert(0, str(LAB10))

SHIFT = 0.2


def main():
    LOGS.mkdir(exist_ok=True)
    for name in ("requests.jsonl", "alerts.jsonl", "drift_demo.log"):
        (LOGS / name).unlink(missing_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(LOGS / "drift_demo.log")])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    os.environ["LAB10_LOG_DIR"] = str(LOGS)
    from fastapi.testclient import TestClient
    from service.app import app
    from service.model import load_model
    from service.monitoring import check_drift, load_reference
    from service.policy import retrain_decision
    from service.preprocessing import to_batch

    data = np.load(LAB10 / "artifacts" / "test_1000.npz")
    images, labels = data["images"].astype(np.float32) / 255.0, data["labels"]
    log = logging.getLogger("lab10.demo")
    out = {"shift": f"+{SHIFT} to every pixel, clipped to [0, 1]"}

    with TestClient(app) as client:
        def send(batch, name):
            right = 0
            for x, y in batch:
                r = client.post("/predict", json={"image": x.tolist()})
                assert r.status_code == 200, r.text
                right += r.json()["prediction"] == int(y)
            log.info("%s: sent %d requests, accuracy %.3f", name, len(batch), right / len(batch))
            return right / len(batch)

        acc = send(list(zip(images[:500], labels[:500])), "phase 1, normal images 0-499")
        check = client.get("/drift").json()
        log.info("drift check after phase 1: alert=%s, KS p=%.3g, PSI=%.3f", check["alert"],
                 check["ks_p_value"], check["psi"])
        out["phase1_normal"] = {"accuracy": acc, "drift_check": check}

        shifted = np.clip(images[500:] + SHIFT, 0, 1)
        acc = send(list(zip(shifted, labels[500:])), f"phase 2, images 500-999 shifted by +{SHIFT}")
        check = client.get("/drift").json()
        log.info("drift check after phase 2: alert=%s, KS p=%.3g, PSI=%.3f", check["alert"],
                 check["ks_p_value"], check["psi"])
        out["phase2_shifted"] = {"accuracy": acc, "drift_check": check}

    reference = load_reference(LAB10 / "artifacts" / "reference.json")
    meta = json.loads((LAB10 / "artifacts" / "model_meta.json").read_text())
    model = load_model(LAB10 / "artifacts" / meta["weights_file"])
    sweep = []
    for kind, fn in [("brighter", lambda x, s: np.clip(x + s, 0, 1)),
                     ("lower contrast", lambda x, s: x * (1 - s))]:
        for s in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3):
            x = fn(images[:500], s).astype(np.float32)
            c = check_drift(x.mean(axis=(1, 2)), reference)
            with torch.inference_mode():
                acc = float((model(to_batch(x)).argmax(1).numpy() == labels[:500]).mean())
            sweep.append({"kind": kind, "size": s, "mean_pixel": round(c["recent_mean"], 4),
                          "ks_p_value": c["ks_p_value"], "psi": round(c["psi"], 4), "alert": c["alert"],
                          "accuracy": acc})
    out["sweep"] = sweep

    week = []
    for day in range(1, 8):
        idx = np.random.default_rng(day).choice(1000, 500, replace=False)
        x = images[idx] + (SHIFT if day >= 3 else 0.0)
        c = check_drift(np.clip(x, 0, 1).mean(axis=(1, 2)), reference)
        retrain, reason = retrain_decision([d["alert"] for d in week] + [c["alert"]])
        week.append({"day": day, "shifted": day >= 3, "alert": c["alert"], "retrain": retrain, "reason": reason})
    out["policy_week"] = week
    (LAB10 / "results" / "drift_demo.json").write_text(json.dumps(out, indent=2))
    for row in sweep:
        print(row)
    for row in week:
        print(row)


if __name__ == "__main__":
    main()

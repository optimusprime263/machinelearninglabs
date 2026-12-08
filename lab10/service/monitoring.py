"""Request logging and input drift detection.

Every /predict request is one JSON line in logs/requests.jsonl: time, input hash, prediction,
confidence, latency, status, and the image's mean pixel value (the drift feature).
Drift: the mean pixel values of the last `window` answered requests are compared with the
training images (artifacts/reference.json) with a two-sample KS test and with PSI over the
training deciles. Alert if p < 0.01 or PSI > 0.2; an alert is also written to logs/alerts.jsonl.
"""
import json
import logging
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

KS_P_ALERT = 0.01
PSI_ALERT = 0.2
WINDOW = 500
MIN_REQUESTS = 100        # fewer answered requests than this: no verdict yet

log = logging.getLogger("lab10.monitoring")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class RequestLogger:
    """Appends one JSON line per request; safe to call from the server's worker threads."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def write(self, record: dict) -> None:
        line = json.dumps({"time": now_iso(), **record})
        with self.lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def load_reference(path: Path) -> dict:
    ref = json.loads(Path(path).read_text())
    ref["sample"] = np.asarray(ref["sample"], dtype=np.float64)
    ref["psi_edges"] = np.asarray(ref["psi_edges"], dtype=np.float64)
    ref["psi_proportions"] = np.asarray(ref["psi_proportions"], dtype=np.float64)
    return ref


def psi(values, edges, expected, eps=1e-4) -> float:
    """Population stability index of `values` against the expected bin shares."""
    bins = np.concatenate([[-np.inf], edges, [np.inf]])
    actual = np.histogram(values, bins=bins)[0] / max(len(values), 1)
    a, e = np.clip(actual, eps, None), np.clip(expected, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def check_drift(values, reference: dict) -> dict:
    values = np.asarray(values, dtype=np.float64)
    out = {"time": now_iso(), "n": int(len(values)), "feature": "mean pixel value",
           "recent_mean": float(values.mean()) if len(values) else None,
           "reference_mean": reference["mean"]}
    if len(values) < MIN_REQUESTS:
        return {**out, "alert": False, "reasons": [f"only {len(values)} requests, need {MIN_REQUESTS}"]}
    ks = ks_2samp(values, reference["sample"])
    p = psi(values, reference["psi_edges"], reference["psi_proportions"])
    reasons = []
    if ks.pvalue < KS_P_ALERT:
        reasons.append(f"KS p = {ks.pvalue:.3g} < {KS_P_ALERT}")
    if p > PSI_ALERT:
        reasons.append(f"PSI = {p:.3f} > {PSI_ALERT}")
    return {**out, "ks_statistic": float(ks.statistic), "ks_p_value": float(ks.pvalue),
            "psi": p, "alert": bool(reasons), "reasons": reasons}


def recent_values(log_path: Path, window: int = WINDOW) -> list:
    """Mean pixel values of the last `window` answered requests in the log."""
    path = Path(log_path)
    if not path.exists():
        return []
    last = deque(maxlen=window)
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("status") == 200 and r.get("mean_pixel") is not None:
                last.append(r["mean_pixel"])
    return list(last)


def run_check(log_dir: Path, reference: dict, window: int = WINDOW) -> dict:
    """Checks the last `window` requests; an alert goes to logs/alerts.jsonl and the log."""
    result = check_drift(recent_values(Path(log_dir) / "requests.jsonl", window), reference)
    if result["alert"]:
        log.warning("DRIFT ALERT: %s", "; ".join(result["reasons"]))
        with (Path(log_dir) / "alerts.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
    return result

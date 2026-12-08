"""Load test at 1, 10, 50 and 100 concurrent users; writes results/loadtest.csv and .json.

Run from lab10/:  python scripts/run_loadtest.py [seconds per level, default 40]
For each level: start a fresh server (uvicorn, 1 worker, 1 torch thread per request) with its
own log folder logs/loadtest/u<N>, send 20 warm-up requests, then run Locust headless with N
users for the given time. --reset-stats drops the ramp-up second from the statistics; the final
Locust stats (--json) are kept in results/locust/u<N>.json.
Client side (Locust): end-to-end time per request, HTTP and JSON included.
Server side (request log): latency_ms, the time inside the /predict handler.
Server and Locust share one laptop CPU, so at high load they compete for it.
"""
import csv
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

LAB10 = Path(__file__).resolve().parents[1]
PY = sys.executable
PORT = 8010
HOST = f"http://127.0.0.1:{PORT}"
LEVELS = [1, 10, 50, 100]
WARMUP = 20


def wait_ready(timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(HOST + "/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("server did not start")


def warm_up():
    images = np.load(LAB10 / "artifacts" / "test_1000.npz")["images"][:WARMUP].astype(np.float32) / 255.0
    for x in images:
        req = urllib.request.Request(HOST + "/predict", data=json.dumps({"image": x.tolist()}).encode(),
                                     headers={"content-type": "application/json"})
        urllib.request.urlopen(req, timeout=10).read()


def percentile(hist, q):
    """Percentile from Locust's response time histogram {ms: count} (ms rounded as Locust does)."""
    times = sorted(hist, key=float)
    counts = np.cumsum([hist[t] for t in times])
    return float(times[int(np.searchsorted(counts, q * counts[-1]))])


def run_level(users, seconds):
    log_dir = LAB10 / "logs" / "loadtest" / f"u{users}"
    if log_dir.exists():
        for p in log_dir.iterdir():
            p.unlink()
    env = {**os.environ, "LAB10_LOG_DIR": str(log_dir), "LAB10_TORCH_THREADS": "1"}
    server = subprocess.Popen([PY, "-m", "uvicorn", "service.app:app", "--port", str(PORT), "--log-level", "warning"],
                              cwd=LAB10, env=env)
    try:
        wait_ready()
        warm_up()
        out = subprocess.run([PY, "-m", "locust", "-f", str(LAB10 / "scripts" / "locustfile.py"), "--headless",
                              "-u", str(users), "-r", str(users), "-t", f"{seconds}s", "--host", HOST,
                              "--reset-stats", "--json", "--skip-log"],
                             cwd=LAB10, check=True, capture_output=True, text=True).stdout
    finally:
        server.terminate()
        server.wait(timeout=30)
    raw = LAB10 / "results" / "locust" / f"u{users}.json"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(out[out.index("["):])
    r = json.loads(raw.read_text())[0]
    duration = r["last_request_timestamp"] - r["start_time"]
    logged = [json.loads(line) for line in (log_dir / "requests.jsonl").read_text().splitlines()][WARMUP:]
    server_ms = np.array([x["latency_ms"] for x in logged if x["status"] == 200])
    return {
        "users": users,
        "requests": r["num_requests"], "failures": r["num_failures"],
        "rps": round(r["num_requests"] / duration, 1),
        "client_p50_ms": percentile(r["response_times"], 0.50),
        "client_p95_ms": percentile(r["response_times"], 0.95),
        "client_p99_ms": percentile(r["response_times"], 0.99),
        "client_mean_ms": round(r["total_response_time"] / r["num_requests"], 2),
        "server_p50_ms": round(float(np.percentile(server_ms, 50)), 3),
        "server_p95_ms": round(float(np.percentile(server_ms, 95)), 3),
        "server_p99_ms": round(float(np.percentile(server_ms, 99)), 3),
        "server_logged": int(len(server_ms)),
    }


def main():
    seconds = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    rows = []
    for users in LEVELS:
        row = run_level(users, seconds)
        print(row, flush=True)
        rows.append(row)
    with open(LAB10 / "results" / "loadtest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (LAB10 / "results" / "loadtest.json").write_text(json.dumps(
        {"seconds_per_level": seconds, "warmup_requests": WARMUP, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()

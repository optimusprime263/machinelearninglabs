"""Lab 9: benchmark of the Lab 3 Fashion-MNIST CNN on this laptop CPU, following protocol.md.

Run from the repository root, plugged in, with other apps closed:
    python lab09/src/lab9.py
Needs the Lab 6 checkpoint data/lab06/checkpoints/main/last.pt (python lab06/src/train.py).
Raw samples and summaries go to lab09/results/.
"""
import csv
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import psutil
import torch
import torch.nn.functional as F
from scipy.stats import mannwhitneyu
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = Path(__file__).resolve().parents[1] / "results"
CHECKPOINT = DATA / "lab06" / "checkpoints" / "main" / "last.pt"
ONNX_PATH = DATA / "lab09" / "cnn.onnx"
WARMUP, REPS = 10, 100
BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]
THREADS = [1, 2, 4, 8, os.cpu_count()]
MATMUL_SIZES = [128, 256, 512, 1024, 2048]
ADD_SIZES = [2 ** 16, 2 ** 20, 2 ** 24]           # 0.75 MB, 12 MB and 192 MB for a + b + out
PEAK_GFLOPS = {"base 2.3 GHz": 6 * 32 * 2.3, "boost 4.2 GHz": 6 * 32 * 4.2}
PEAK_GBS = 2 * 8 * 3200 / 1000                    # dual-channel DDR4-3200
RUNTIME_ROUNDS = 5
TF = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])


class CNN(nn.Module):
    """The Lab 3 CNN, laid out as in lab06/src/model.py so the checkpoint loads."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 10))

    def forward(self, x):
        return self.net(x)


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def load_model():
    model = CNN()
    model.load_state_dict(torch.load(CHECKPOINT)["model"])
    return model.eval()


def test_images(n):
    test = datasets.FashionMNIST(DATA, train=False, download=True, transform=TF)
    idx = torch.randperm(len(test), generator=torch.Generator().manual_seed(SEED))[:n]
    return torch.stack([test[int(i)][0] for i in idx])


def time_calls(fn, inputs, warmup=WARMUP, reps=REPS):
    """Milliseconds per call: `warmup` unrecorded calls, then `reps` recorded ones."""
    for i in range(warmup):
        fn(inputs[i % len(inputs)])
    out = np.empty(reps)
    for i in range(reps):
        x = inputs[i % len(inputs)]
        start = time.perf_counter()
        fn(x)
        out[i] = time.perf_counter() - start
    return out * 1000


def summary(ms):
    return {"p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
            "p99_ms": float(np.percentile(ms, 99)), "mean_ms": float(ms.mean()),
            "std_ms": float(ms.std(ddof=1)), "min_ms": float(ms.min()), "max_ms": float(ms.max())}


def write_csv(name, rows):
    with open(RESULTS / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def environment():
    battery = psutil.sensors_battery()
    procs = []
    for p in psutil.process_iter(["name"]):
        try:
            p.cpu_percent(None)
            procs.append(p)
        except psutil.Error:
            pass
    time.sleep(1.0)
    busy = []
    for p in procs:
        try:
            load = p.cpu_percent(None)
            if load >= 1.0 and p.pid not in (0, os.getpid()):   # pid 0 = System Idle Process
                busy.append({"process": p.info["name"], "cpu_percent": load})
        except psutil.Error:
            pass
    return {"plugged_in": bool(battery.power_plugged) if battery else None,
            "battery_percent": battery.percent if battery else None,
            "torch_threads_default": torch.get_num_threads(),
            "logical_cpus": os.cpu_count(), "physical_cores": psutil.cpu_count(logical=False),
            "other_processes_using_cpu": sorted(busy, key=lambda b: -b["cpu_percent"])[:10],
            "torch": torch.__version__, "onnxruntime": ort.__version__}


# ------------------------------------------------------------- 2. latency
def cold_start_child():
    """Helper mode: one fresh process, times the very first calls one by one."""
    t0 = time.perf_counter()
    model = load_model()
    x = test_images(1)
    setup = time.perf_counter() - t0
    calls = []
    with torch.inference_mode():
        for _ in range(10):
            start = time.perf_counter()
            model(x)
            calls.append((time.perf_counter() - start) * 1000)
    print(json.dumps({"setup_s": setup, "calls_ms": calls}))


def single_sample(model, images):
    inputs = [images[i:i + 1] for i in range(len(images))]
    with torch.inference_mode():
        ms = time_calls(model, inputs)
    write_csv("latency_samples.csv", [{"repetition": i + 1, "latency_ms": v} for i, v in enumerate(ms)])
    stats = summary(ms)

    cold = []
    for run in range(5):
        out = subprocess.run([sys.executable, "-B", "-W", "ignore", __file__, "--cold-start"],
                             cwd=ROOT, capture_output=True, text=True)
        if out.returncode != 0:
            raise RuntimeError(out.stderr)
        calls = json.loads(out.stdout.strip().splitlines()[-1])["calls_ms"]
        cold.append({"process": run + 1, "call_1_ms": calls[0], "call_2_ms": calls[1],
                     "calls_3_to_10_median_ms": float(np.median(calls[2:]))})
    write_csv("cold_start.csv", cold)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(ms, bins=30, color="tab:blue", alpha=0.8)
    for key, color in (("p50_ms", "black"), ("p95_ms", "tab:orange"), ("p99_ms", "tab:red")):
        ax.axvline(stats[key], color=color, linestyle="--", label=f"{key[:3]} = {stats[key]:.3f} ms")
    ax.set_xlabel("Latency of one single-image call (ms)")
    ax.set_ylabel("Calls (of 100)")
    ax.set_title("Single-sample latency, PyTorch, 10 warm-up + 100 measured calls")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "latency_histogram.png", dpi=150)
    plt.close(fig)
    return stats, cold


# --------------------------------------------------------- 3. throughput
def throughput(model, images):
    rows = []
    with torch.inference_mode():
        for bs in BATCHES:
            inputs = [images[s:s + bs] for s in range(0, len(images) - bs + 1, bs)]
            ms = time_calls(model, inputs)
            p50 = float(np.percentile(ms, 50))
            rows.append({"batch_size": bs, "p50_ms": p50, "images_per_second": bs / p50 * 1000})
    for prev, cur in zip(rows, rows[1:]):
        cur["gain_vs_half_batch"] = cur["images_per_second"] / prev["images_per_second"] - 1
    rows[0]["gain_vs_half_batch"] = ""
    write_csv("throughput.csv", rows)
    plateau = next((r["batch_size"] for r in rows[1:] if r["gain_vs_half_batch"] < 0.10), None)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot([r["batch_size"] for r in rows], [r["images_per_second"] for r in rows], "o-")
    ax.set_xscale("log", base=2)
    ax.set_xticks(BATCHES, [str(b) for b in BATCHES])
    if plateau:
        ax.axvline(plateau, color="grey", linestyle=":", label=f"gain < 10 % from batch {plateau}")
        ax.legend()
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Images per second")
    ax.set_title("Throughput against batch size (p50 of 100 calls)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "throughput.png", dpi=150)
    plt.close(fig)
    return plateau


# ------------------------------------------------------------ 4. threads
def thread_scaling(model, images):
    default = torch.get_num_threads()
    single = [images[i:i + 1] for i in range(len(images))]
    batch = [images[:128]]
    rows = []
    with torch.inference_mode():
        for t in THREADS:
            torch.set_num_threads(t)
            rows.append({"threads": t,
                         "single_p50_ms": float(np.percentile(time_calls(model, single), 50)),
                         "batch128_p50_ms": float(np.percentile(time_calls(model, batch), 50))})
    torch.set_num_threads(default)
    for r in rows:
        r["single_speedup"] = rows[0]["single_p50_ms"] / r["single_p50_ms"]
        r["batch128_speedup"] = rows[0]["batch128_p50_ms"] / r["batch128_p50_ms"]
    write_csv("threads.csv", rows)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(THREADS, THREADS, "k--", label="ideal (linear)")
    ax.plot(THREADS, [r["batch128_speedup"] for r in rows], "o-", label="batch 128")
    ax.plot(THREADS, [r["single_speedup"] for r in rows], "o-", label="batch 1")
    ax.axvline(psutil.cpu_count(logical=False), color="grey", linestyle=":", label="6 physical cores")
    ax.set_xlabel("PyTorch intra-op threads")
    ax.set_ylabel("Speedup over 1 thread")
    ax.set_title("Thread scaling (p50 of 100 calls)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "threads.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------ 5. roofline
def roofline():
    rows = []
    for n in MATMUL_SIZES:
        a, b = torch.randn(n, n), torch.randn(n, n)
        ms = time_calls(lambda _: a @ b, [None], reps=REPS if n <= 512 else 20)
        t = np.percentile(ms, 50) / 1000
        rows.append({"operation": f"matmul {n}x{n}", "size": n, "flops": 2 * n ** 3,
                     "bytes": 3 * 4 * n * n, "p50_ms": t * 1000,
                     "achieved_gflops": 2 * n ** 3 / t / 1e9, "achieved_gbs": 3 * 4 * n * n / t / 1e9})
    for n in ADD_SIZES:
        a, b, c = torch.randn(n), torch.randn(n), torch.empty(n)
        ms = time_calls(lambda _: torch.add(a, b, out=c), [None])
        t = np.percentile(ms, 50) / 1000
        rows.append({"operation": f"add N={n}", "size": n, "flops": n, "bytes": 3 * 4 * n,
                     "p50_ms": t * 1000, "achieved_gflops": n / t / 1e9,
                     "achieved_gbs": 3 * 4 * n / t / 1e9})
    balance = {k: v / PEAK_GBS for k, v in PEAK_GFLOPS.items()}
    for r in rows:
        r["intensity_flop_per_byte"] = r["flops"] / r["bytes"]
        roof = min(PEAK_GFLOPS["base 2.3 GHz"], r["intensity_flop_per_byte"] * PEAK_GBS)
        r["roof_gflops_at_base"] = roof
        r["percent_of_roof"] = 100 * r["achieved_gflops"] / roof
        r["bound"] = ("compute-bound" if r["intensity_flop_per_byte"] > balance["boost 4.2 GHz"]
                      else "memory-bound")
    write_csv("roofline.csv", rows)

    fig, ax = plt.subplots(figsize=(8, 5))
    ai = np.logspace(-2, 3, 200)
    for label, peak in PEAK_GFLOPS.items():
        ax.plot(ai, np.minimum(peak, ai * PEAK_GBS), "--", label=f"roof, {label}")
    for r in rows:
        ax.scatter(r["intensity_flop_per_byte"], r["achieved_gflops"], s=40)
        ax.annotate(r["operation"], (r["intensity_flop_per_byte"], r["achieved_gflops"]),
                    fontsize=7, textcoords="offset points", xytext=(4, 4))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP per byte of memory traffic)")
    ax.set_ylabel("Achieved GFLOP/s")
    ax.set_title(f"Roofline: peak memory {PEAK_GBS:.1f} GB/s, peak FP32 441.6-806.4 GFLOP/s")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(RESULTS / "roofline.png", dpi=150)
    plt.close(fig)
    return balance


# --------------------------------------------------------------- 6. energy
def energy():
    import codecarbon.core.gpu
    from codecarbon import OfflineEmissionsTracker
    # The laptop's GeForce MX450 does not report energy through NVML, and CodeCarbon 2.4.2 then
    # fails to start. Nothing here runs on that GPU, so GPU tracking is switched off.
    codecarbon.core.gpu.is_gpu_details_available = lambda: False
    (RESULTS / "codecarbon_raw.csv").unlink(missing_ok=True)      # CodeCarbon appends to it
    full = datasets.FashionMNIST(DATA, train=True, download=True, transform=TF)
    train_set, _ = random_split(full, [55000, 5000], generator=torch.Generator().manual_seed(SEED))
    test = datasets.FashionMNIST(DATA, train=False, download=True, transform=TF)
    rows = []

    def track(name, fn):
        tracker = OfflineEmissionsTracker(country_iso_code="POL", project_name=name,
                                          output_dir=str(RESULTS), output_file="codecarbon_raw.csv",
                                          measure_power_secs=1, log_level="error")
        tracker.start()
        start = time.perf_counter()
        fn()
        seconds = time.perf_counter() - start
        tracker.stop()
        d = tracker.final_emissions_data
        rows.append({"run": name, "seconds": round(seconds, 1),
                     "energy_kwh": d.energy_consumed, "cpu_energy_kwh": d.cpu_energy,
                     "ram_energy_kwh": d.ram_energy, "cpu_power_w": d.cpu_power,
                     "ram_power_w": d.ram_power, "emissions_kg_co2eq": d.emissions,
                     "grid_g_co2eq_per_kwh": 1000 * d.emissions / d.energy_consumed,
                     "ram_total_gb": d.ram_total_size, "cpu_model_detected": d.cpu_model,
                     "country": d.country_name})

    def train_two_epochs():
        set_seed()
        model = CNN()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loader = DataLoader(train_set, batch_size=128, shuffle=True,
                            generator=torch.Generator().manual_seed(SEED))
        for _ in range(2):
            for x, y in loader:
                opt.zero_grad()
                F.cross_entropy(model(x), y).backward()
                opt.step()

    def infer_test_set():
        model = load_model()
        with torch.inference_mode():
            for i in range(len(test)):
                model(test[i][0].unsqueeze(0))

    track("training: 2 epochs, 55,000 images", train_two_epochs)
    track("inference: 10,000 test images, one at a time", infer_test_set)
    write_csv("energy.csv", rows)
    return rows


# ------------------------------------------------- 7. PyTorch vs ONNX Runtime
def runtime_comparison(model, images):
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, images[:1], ONNX_PATH, input_names=["image"], output_names=["logits"],
                      opset_version=17, dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    torch_inputs = [images[i:i + 1] for i in range(len(images))]
    ort_inputs = [x.numpy() for x in torch_inputs]
    with torch.inference_mode():
        max_diff = max(float(np.abs(model(x).numpy() - session.run(None, {"image": x.numpy()})[0]).max())
                       for x in torch_inputs)
    runners = {"PyTorch": (lambda x: model(x), torch_inputs),
               "ONNX Runtime": (lambda x: session.run(None, {"image": x}), ort_inputs)}
    rows = []
    with torch.inference_mode():
        for rnd in range(RUNTIME_ROUNDS):
            order = list(runners) if rnd % 2 == 0 else list(runners)[::-1]
            for name in order:
                fn, inputs = runners[name]
                rows.append({"round": rnd + 1, "runtime": name, **summary(time_calls(fn, inputs))})
    write_csv("runtime_comparison.csv", rows)
    p50 = {name: np.array([r["p50_ms"] for r in rows if r["runtime"] == name]) for name in runners}
    test = mannwhitneyu(p50["PyTorch"], p50["ONNX Runtime"], alternative="two-sided")
    verdict = {
        "max_abs_logit_difference": max_diff,
        "pytorch_p50_mean_ms": float(p50["PyTorch"].mean()),
        "pytorch_p50_std_ms": float(p50["PyTorch"].std(ddof=1)),
        "onnxruntime_p50_mean_ms": float(p50["ONNX Runtime"].mean()),
        "onnxruntime_p50_std_ms": float(p50["ONNX Runtime"].std(ddof=1)),
        "difference_ms": float(p50["PyTorch"].mean() - p50["ONNX Runtime"].mean()),
        "ranges_overlap": bool(p50["PyTorch"].min() <= p50["ONNX Runtime"].max()
                               and p50["ONNX Runtime"].min() <= p50["PyTorch"].max()),
        "mann_whitney_p": float(test.pvalue),
    }
    return verdict


def main():
    if "--cold-start" in sys.argv:
        cold_start_child()
        return
    set_seed()
    RESULTS.mkdir(exist_ok=True)
    env = environment()
    print(json.dumps(env, indent=1), flush=True)
    if not env["plugged_in"]:
        print("WARNING: the laptop is on battery; protocol.md requires it to be plugged in.", flush=True)

    model = load_model()
    images = test_images(200)
    stats, cold = single_sample(model, images[:100])
    print("2. single sample:", stats, flush=True)
    plateau = throughput(model, images)
    print("3. throughput stops improving at batch", plateau, flush=True)
    thread_scaling(model, images)
    print("4. threads done", flush=True)
    balance = roofline()
    print("5. roofline done", flush=True)
    energy_rows = energy()
    print("6. energy:", energy_rows, flush=True)
    verdict = runtime_comparison(model, images[:100])
    print("7. runtimes:", verdict, flush=True)

    (RESULTS / "summary.json").write_text(json.dumps({
        "environment": env, "single_sample": stats, "cold_start": cold,
        "throughput_plateau_batch": plateau, "machine_balance_flop_per_byte": balance,
        "peak_gflops": PEAK_GFLOPS, "peak_memory_gbs": PEAK_GBS,
        "energy": energy_rows, "runtime_comparison": verdict}, indent=2), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()

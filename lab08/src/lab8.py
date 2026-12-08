"""Lab 8: quantization and ONNX export of the Lab 7 models (Fashion-MNIST).

Run from the repository root: python lab08/src/lab8.py
Needs the trained Lab 7 weights in data/lab07/ (python lab07/src/lab7.py makes them).
Outputs go to lab08/results/; ONNX files go to data/lab08/ (not committed).
"""
import copy
import csv
import io
import random
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.ao.quantization import get_default_qconfig_mapping, quantize_dynamic
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from models import CNN, LAB7_MODELS

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
LAB7 = DATA / "lab07"
ONNX_DIR = DATA / "lab08"
RESULTS = Path(__file__).resolve().parents[1] / "results"
BACKEND = "fbgemm"                 # x86 CPU (AMD Ryzen 5 5600U); qnnpack would be for ARM / Apple
CALIBRATION_IMAGES = 500
NORMALIZE = transforms.Normalize((0.2860,), (0.3530,))


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def load_data():
    tf = transforms.Compose([transforms.ToTensor(), NORMALIZE])
    full = datasets.FashionMNIST(DATA, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(DATA, train=False, download=True, transform=tf)
    train, _ = random_split(full, [55000, 5000], generator=torch.Generator().manual_seed(SEED))
    pick = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED))[:CALIBRATION_IMAGES]
    calibration = torch.stack([train[int(i)][0] for i in pick])
    return calibration, DataLoader(test, batch_size=512)


def load_lab7(name):
    arch, filename = LAB7_MODELS[name]
    model = CNN(*arch)
    model.load_state_dict(torch.load(LAB7 / filename))
    return model.eval()


def accuracy(fn, test_loader):
    correct = total = 0
    with torch.inference_mode():
        for x, y in test_loader:
            correct += (torch.as_tensor(fn(x)).argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


def state_dict_kb(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return len(buffer.getvalue()) / 1024


def write_csv(name, rows):
    with open(RESULTS / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ------------------------------------------------- 1. Quantization by hand
def quantize_symmetric(w, bits, per_channel):
    """Symmetric quantization: scale = max|W| / (2^(bits-1) - 1), zero-point 0.
    Per channel means one scale per output row instead of one for the whole tensor."""
    qmax = 2 ** (bits - 1) - 1                      # 127 for 8 bits, 7 for 4, 1 for 2
    if per_channel:
        scale = w.abs().amax(dim=1, keepdim=True) / qmax
    else:
        scale = w.abs().max() / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    return q, q.float() * scale


def manual_quantization(model, test_loader):
    """Quantize fc1.weight (320 x 3136, 98 % of the parameters) at 8, 4 and 2 bits."""
    w = model.fc1.weight.detach()
    power = (w ** 2).mean().item()
    rows = []
    for bits in (8, 4, 2):
        for per_channel in (False, True):
            q, w_hat = quantize_symmetric(w, bits, per_channel)
            mse = ((w - w_hat) ** 2).mean().item()
            probe = copy.deepcopy(model)
            with torch.no_grad():
                probe.fc1.weight.copy_(w_hat)
            rows.append({"bits": bits, "scaling": "per-channel" if per_channel else "per-tensor",
                         "int_range": f"[-{2 ** (bits - 1) - 1}, {2 ** (bits - 1) - 1}]",
                         "levels_used": int(q.unique().numel()), "mse": mse,
                         "sqnr_db": 10 * np.log10(power / mse),
                         "max_abs_error": (w - w_hat).abs().max().item(),
                         "accuracy_with_this_fc1": accuracy(probe, test_loader)})
    return rows


# ------------------------------------------ 2-3. PyTorch quantization
def dynamic_quant(model):
    """Weights of Linear layers stored as int8; activations quantized on the fly at run time."""
    return quantize_dynamic(copy.deepcopy(model), {nn.Linear}, dtype=torch.qint8)


def static_quant(model, calibration):
    """Weights and activations int8. Observers record activation ranges on calibration data."""
    qconfig = get_default_qconfig_mapping(BACKEND)
    prepared = prepare_fx(copy.deepcopy(model), qconfig, example_inputs=(calibration[:1],))
    with torch.inference_mode():
        for batch in calibration.split(100):
            prepared(batch)
    return convert_fx(prepared)


# ------------------------------------------------------------- 4. ONNX
def export_onnx(model, name, test_loader):
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    path = ONNX_DIR / f"{name}.onnx"
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), path, input_names=["image"],
                      output_names=["logits"], opset_version=17,
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    onnx.checker.check_model(onnx.load(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    with torch.inference_mode():
        for x, _ in test_loader:
            expected = model(x).numpy()
            got = session.run(None, {"image": x.numpy()})[0]
            max_diff = max(max_diff, float(np.abs(expected - got).max()))
    return path, session, max_diff


# ------------------------------------------------------------- latency
def interleaved_latency_ms(fns, batch, runs):
    x = torch.randn(batch, 1, 28, 28)
    x_np = x.numpy()
    times = {name: [] for name in fns}
    with torch.inference_mode():
        for name, (fn, wants_numpy) in fns.items():
            fn(x_np if wants_numpy else x)                       # warm-up
        for _ in range(runs):
            for name, (fn, wants_numpy) in fns.items():
                start = time.perf_counter()
                fn(x_np if wants_numpy else x)
                times[name].append(time.perf_counter() - start)
    return {name: statistics.median(t) * 1000 for name, t in times.items()}


def main():
    set_seed()
    torch.backends.quantized.engine = BACKEND
    RESULTS.mkdir(exist_ok=True)
    calibration, test_loader = load_data()
    print(f"torch {torch.__version__}, quantization backend {torch.backends.quantized.engine}, "
          f"onnxruntime {ort.__version__}", flush=True)

    base, pruned, distilled = (load_lab7(n) for n in ("baseline", "pruned", "distilled"))

    # 1. manual quantization of one tensor
    write_csv("manual_quantization.csv", manual_quantization(base, test_loader))
    print("1. manual quantization done", flush=True)

    # 2-3. dynamic and static quantization; calibration on real vs unrepresentative data
    variants = {"baseline (fp32)": base, "pruned (fp32)": pruned, "distilled (fp32)": distilled,
                "dynamic quant": dynamic_quant(base),
                "static quant": static_quant(base, calibration),
                "pruned + static quant": static_quant(pruned, calibration),
                "distilled + static quant": static_quant(distilled, calibration)}
    noise = NORMALIZE(torch.rand(CALIBRATION_IMAGES, 1, 28, 28))
    black = NORMALIZE(torch.zeros(CALIBRATION_IMAGES, 1, 28, 28))
    calib_rows = []
    for label, data in (("500 real training images", calibration), ("500 uniform-noise images", noise),
                        ("500 black images", black)):
        calib_rows.append({"calibration_data": label,
                           "static_quant_accuracy": accuracy(static_quant(base, data), test_loader)})
    write_csv("calibration_data.csv", calib_rows)
    print("2-3. quantized models ready", flush=True)

    # 4. ONNX export of the float baseline, checked against PyTorch, run in ONNX Runtime
    onnx_path, session, max_diff = export_onnx(base, "baseline", test_loader)
    onnx_acc = accuracy(lambda x: session.run(None, {"image": x.numpy()})[0], test_loader)
    write_csv("onnx_check.csv", [{"model": "baseline", "opset": 17,
                                  "max_abs_logit_difference": max_diff,
                                  "within_1e-4": max_diff < 1e-4,
                                  "pytorch_accuracy": accuracy(base, test_loader),
                                  "onnxruntime_accuracy": onnx_acc,
                                  "onnx_file_kb": onnx_path.stat().st_size / 1024}])
    print(f"4. ONNX max |difference| {max_diff:.2e}", flush=True)

    # 5. one table for all variants; latency measured together, calls interleaved
    fns = {name: (m, False) for name, m in variants.items()}
    fns["baseline ONNX Runtime (fp32)"] = (lambda x: session.run(None, {"image": x}), True)
    lat1 = interleaved_latency_ms(fns, 1, runs=300)
    lat128 = interleaved_latency_ms(fns, 128, runs=40)
    params = {"baseline": sum(p.numel() for p in base.parameters()),
              "pruned": sum(p.numel() for p in pruned.parameters()),
              "distilled": sum(p.numel() for p in distilled.parameters())}
    rows = []
    for name in fns:
        family = "pruned" if "pruned" in name else "distilled" if "distilled" in name else "baseline"
        if name.startswith("baseline ONNX"):
            size, acc = onnx_path.stat().st_size / 1024, onnx_acc
        else:
            size, acc = state_dict_kb(variants[name]), accuracy(variants[name], test_loader)
        rows.append({"variant": name, "parameters": params[family], "test_accuracy": round(acc, 4),
                     "size_kb": round(size, 1), "latency_b1_ms": round(lat1[name], 4),
                     "latency_b128_ms": round(lat128[name], 3)})
        print(rows[-1], flush=True)
    write_csv("variants.csv", rows)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for r in rows:
        for ax, key in ((a1, "latency_b1_ms"), (a2, "size_kb")):
            ax.scatter(r[key], r["test_accuracy"] * 100, s=60)
            ax.annotate(r["variant"], (r[key], r["test_accuracy"] * 100), fontsize=7,
                        textcoords="offset points", xytext=(4, 4))
    a1.set_xlabel("Latency, batch 1 (ms)")
    a1.set_ylabel("Test accuracy (%)")
    a2.set_xlabel("Size on disk (KB, log scale)")
    a2.set_xscale("log")
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
    fig.suptitle("Lab 7 models with and without quantization (Fashion-MNIST, CPU)")
    fig.tight_layout()
    fig.savefig(RESULTS / "variants.png", dpi=150)
    plt.close(fig)
    print("done", flush=True)


if __name__ == "__main__":
    main()

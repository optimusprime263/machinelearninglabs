# Lab 9 benchmark protocol

Written before any measurement was taken. It follows the benchmark checklist
of Reddi, Chapter 12 ("Benchmark Components" in the edition named in the
manual, "Benchmark Carpentry" §12.2 in the current online edition): claim,
task and data, model and metrics, harness, system specification and run
rules, interpretation.

## 1. Claim to test

How fast does a small Fashion-MNIST CNN answer one image on this laptop CPU,
how stable is that time, and how does it change with batch size, thread
count and runtime (PyTorch against ONNX Runtime)? Which simple operations on
this CPU are limited by compute and which by memory bandwidth?

## 2. Task and data

- **Workload:** single-sample inference, one 1×28×28 Fashion-MNIST image per
  call. Batch sizes 1, 2, 4, 8, 16, 32, 64 and 128 are used only for the
  throughput study.
- **Input:** real test images from `torchvision.datasets.FashionMNIST`,
  normalised with mean 0.2860 and std 0.3530. The inputs are drawn once with
  seed 42 and reused for every run.
- The energy estimate also covers one training run (2 epochs on the 55,000
  training images) and one inference run (all 10,000 test images, one at a
  time).

## 3. Model and metrics

- **Model:** the Lab 3 CNN (conv 1→16, conv 16→32, linear 1568→10; 20,490
  parameters), with the weights trained in Lab 6
  (`data/lab06/checkpoints/main/last.pt`). It runs in `eval()` mode inside
  `torch.inference_mode()`.
- **Latency:** wall-clock time of one forward call, measured with
  `time.perf_counter()`. Reported as p50, p95 and p99 (linear interpolation
  in `numpy.percentile`), plus mean, standard deviation, minimum and maximum.
  The p50 is the headline number.
- **Throughput:** images per second = batch size / median batch latency.
- **Thread scaling:** speedup = latency with 1 thread / latency with n
  threads, compared with the ideal speedup n.
- **Roofline:**
  - matrix multiplication achieves 2·n³ / time FLOP/s;
  - an element-wise add achieves 3·4·N / time bytes/s (two float32 inputs
    read, one output written).
- **Energy and carbon:** CodeCarbon 2.4.2, `OfflineEmissionsTracker` with
  country code POL (Poland). These are estimates, not measurements.

## 4. Harness

- One script, `src/lab9.py`, writes every raw sample to `results/`, so all
  percentiles can be recomputed.
- **Every measured configuration:** 10 warm-up calls that are not recorded,
  then 100 recorded repetitions. Matrix products of size 1024 and 2048 use
  20 repetitions, because a single 2048 product takes tens of milliseconds.
- **Cold start:** measured separately in 5 fresh Python processes. The first
  call in each process is recorded on its own, before any warm-up.
- **PyTorch against ONNX Runtime:** the whole single-sample protocol is
  repeated 5 times. The two runtimes alternate in every round, so that a
  change in CPU speed affects both. The run-to-run spread of p50 is reported
  next to the difference.
- **Seed:** 42 for Python, NumPy and PyTorch.

## 5. System specification and run rules

- **CPU:** AMD Ryzen 5 5600U (Zen 3), 6 cores / 12 threads, 2.3 GHz base,
  4.2 GHz max boost, 16 MB L3, 15 W TDP.
- **Memory:** 2 × 8 GB DDR4-3200 in two channels.
- **OS and software:** Windows 11. Python 3.11.8 in `.venv`, with
  PyTorch 2.3.1 (CPU), ONNX Runtime 1.18.0 and CodeCarbon 2.4.2; all
  versions are in `results/versions.txt`.
- **Peak values used for the roofline:** these are theoretical values worked
  out from the specification. AMD does not publish a FLOP/s figure.
  - Compute: 6 cores × 32 FP32 FLOP per cycle (two 256-bit FMA units)
    × 2.3 GHz = 441.6 GFLOP/s at base clock, and 806.4 GFLOP/s at 4.2 GHz.
    The sustained all-core clock lies between the two.
  - Memory: 2 channels × 8 bytes × 3200 MT/s = 51.2 GB/s.
- **Controlled conditions:**
  - the laptop is plugged in, which the script checks and records;
  - other applications (browser, ChatGPT, Telegram) are closed before the
    run;
  - nothing else is started during the run;
  - PyTorch uses its default 6 intra-op threads, except in the thread
    study.
- **Thread study:** 1, 2, 4, 8 and 12 threads (12 = all logical
  processors), set with `torch.set_num_threads`.

## 6. Interpretation rules

- **Differences:** a difference between two configurations counts only if it
  is larger than the run-to-run spread measured under this same protocol.
- **Throughput limit:** throughput "stops improving" at the first batch size
  where doubling the batch gives less than a 10 % gain in images per second.
- **Roofline classification:** each operation is classified by comparing its
  arithmetic intensity with the machine balance (peak FLOP/s ÷ peak bytes/s,
  8.6 to 15.8 FLOP per byte), and the achieved performance with the
  roof it hits.
- **Limits of the results:** they hold for this laptop, this software and
  these conditions only. Windows background services, CPU frequency boosting
  and temperature cannot be fully controlled; their effect shows up in p95
  and p99 and in the run-to-run spread, and is reported rather than hidden.

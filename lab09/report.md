# Lab 9: benchmarking and acceleration concepts

## Goal

Measure honestly how fast a small Fashion-MNIST CNN runs on this laptop CPU.
The protocol is written before measuring. The lab reports:

- latency as percentiles, not a single number;
- how throughput grows with batch size and thread count;
- which simple operations are limited by compute and which by memory;
- the energy and carbon of a training run and an inference run;
- whether ONNX Runtime is really faster than PyTorch.

## Method

The full protocol, written before any measurement, is in `protocol.md`.
In short:

- **Model:** the Lab 3 CNN with the weights trained in Lab 6. It is conv 1→16,
  conv 16→32, linear 1568→10, with 20,490 parameters. `eval()` mode inside
  `torch.inference_mode()`.
- **Inputs:** real Fashion-MNIST test images, drawn once with seed 42.
- **Every configuration:** 10 warm-up calls, then 100 recorded calls (20 for
  the 1024 and 2048 matrix products). Every raw sample is saved.
- **Cold start:** 5 fresh Python processes. Each one times its first 10 calls,
  with no warm-up.
- **Throughput:** batch sizes 1 to 128. **Threads:** 1, 2, 4, 8 and 12, set
  with `torch.set_num_threads`.
- **Roofline:**
  - matrix products n×n for n = 128 to 2048, achieved FLOP/s = 2n³ / time;
  - element-wise add of N floats into a preallocated output, bandwidth =
    3·4·N / time.
- **Energy:** CodeCarbon 2.4.2, `OfflineEmissionsTracker`, country Poland.
  Measured on 2 training epochs on 55,000 images and on 10,000 single-image
  inferences.
- **PyTorch against ONNX Runtime:** the single-sample protocol repeated in
  5 rounds. The two runtimes alternate within every round. The difference is
  compared with the spread between rounds, and with a Mann-Whitney test on
  the 5 p50 values of each.

**Hardware and software.**

- **CPU:** AMD Ryzen 5 5600U, 6 cores / 12 threads, 2.3 GHz base, 4.2 GHz
  boost, 16 MB L3.
- **Memory:** 2 × 8 GB DDR4-3200.
- **Software:** Windows 11, Python 3.11.8, PyTorch 2.3.1 (CPU), ONNX Runtime
  1.18.0. All versions are in `results/versions.txt`.

**Theoretical peaks** (AMD publishes no FLOP/s figure, so they are worked
out from the specification):

- **Compute:** 6 cores × 32 FP32 FLOP per cycle = 441.6 GFLOP/s at
  2.3 GHz and 806.4 GFLOP/s at 4.2 GHz.
- **Memory:** 2 channels × 8 bytes × 3200 MT/s = 51.2 GB/s.
- **Machine balance:** 8.6 to 15.8 FLOP per byte.

**Deviation from the protocol.**

- **What happened:** the laptop was plugged in, as planned, and the script
  confirmed it. But some applications stayed open: Chrome, Telegram, VS Code
  and Notepad, plus the Claude app, which I used during the run.
- **How much they used:** the script recorded the load of every other process
  just before the measurements. The largest were Notepad (12 % of one logical
  CPU), two Claude processes (about 9.5 % each), Windows System (8 %) and the
  window manager (4.5 %). Chrome used 1.4 %.
- **Effect:** in total, other programs used about half of one of the
  12 logical CPUs. This may widen p95 and p99 a little. It does not change
  the comparisons, because the compared variants ran in alternation.

## Results

### Single-sample latency (`results/latency_samples.csv`, `results/latency_histogram.png`)

| p50 | p95 | p99 | Mean | Std | Min | Max |
|---|---|---|---|---|---|---|
| 0.254 ms | 0.302 ms | 0.328 ms | 0.256 ms | 0.030 ms | 0.196 ms | 0.332 ms |

![Latency histogram](results/latency_histogram.png)

After warm-up the distribution is narrow: p99 is only 1.29 times p50.

**Cold start** (`results/cold_start.csv`, 5 fresh processes):

| | First call | Second call | Calls 3 to 10 (median) |
|---|---|---|---|
| range over 5 processes | 3.50 to 4.00 ms | 0.21 to 0.29 ms | 0.18 to 0.20 ms |

The first call in a new process is about 20 times slower than the rest.
PyTorch only now chooses and prepares its kernels and allocates the buffers.
A service that starts a new process per request, or that reports the mean
of its first calls, would show this cost. This is why the protocol has
10 warm-up calls.

### Throughput against batch size (`results/throughput.csv`, `results/throughput.png`)

| Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| p50 per batch | 0.187 ms | 0.399 ms | 0.482 ms | 0.635 ms | 0.935 ms | 1.585 ms | 3.428 ms | 6.421 ms |
| images per second | 5,349 | 5,018 | 8,292 | 12,605 | 17,118 | 20,194 | 18,668 | 19,934 |
| gain vs half the batch | | −6 % | +65 % | +52 % | +36 % | +18 % | −8 % | +7 % |

![Throughput against batch size](results/throughput.png)

- **By the rule written in advance**, throughput "stops improving" at
  batch 2. There, doubling the batch gave −6 %.
- **That reading is wrong.** It is a single dip, and throughput then grows
  for three more doublings.
- **After the fact:** throughput stops improving at batch 32. Its
  20,194 images/s is the highest value, and 64 and 128 stay within 8 % of
  it. This is 3.8 times the throughput at batch 1.
- **Lesson:** a "first time below 10 %" rule is fragile when one noisy point
  can trigger it. A better rule is "the smallest batch that no larger batch
  beats by more than 10 %", which also gives 32.

### Thread scaling (`results/threads.csv`, `results/threads.png`)

| Threads | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|
| batch 1, p50 | 0.248 ms | 0.193 ms | 0.189 ms | 0.255 ms | 0.285 ms |
| batch 1, speedup | 1.00 | 1.28 | 1.31 | 0.97 | 0.87 |
| batch 128, p50 | 19.06 ms | 10.24 ms | 7.63 ms | 5.16 ms | 4.17 ms |
| batch 128, speedup | 1.00 | 1.86 | 2.50 | 3.69 | 4.56 |

![Thread scaling](results/threads.png)

- **Batch 1:** a single image is too little work to split. The best is
  4 threads at only 1.31×. With 8 or 12 threads it gets slower than with one,
  because starting and synchronising the threads costs more than they save.
- **Batch 128:** it scales, but far from the ideal: 4.56× on 12 threads
  against 12×. Above 6 threads the extra threads are SMT siblings sharing the
  same 6 cores. The parts of the forward pass that run in one thread do not
  speed up at all (Amdahl's law).

### Roofline (`results/roofline.csv`, `results/roofline.png`)

| Operation | Intensity (FLOP/byte) | Achieved | % of roof | Class |
|---|---|---|---|---|
| matmul 128 | 21.3 | 195 GFLOP/s | 44 % | compute-bound |
| matmul 256 | 42.7 | 246 GFLOP/s | 56 % | compute-bound |
| matmul 512 | 85.3 | 318 GFLOP/s | 72 % | compute-bound |
| matmul 1024 | 170.7 | 339 GFLOP/s | 77 % | compute-bound |
| matmul 2048 | 341.3 | 342 GFLOP/s | 78 % | compute-bound |
| add N = 65,536 (0.8 MB) | 0.083 | 62.9 GB/s | 123 % | memory-bound (cache) |
| add N = 1,048,576 (12.6 MB) | 0.083 | 191.1 GB/s | 373 % | memory-bound (L3 cache) |
| add N = 16,777,216 (201 MB) | 0.083 | 16.0 GB/s | 31 % | memory-bound (DRAM) |

The "% of roof" column is measured against the base-clock compute roof
(441.6 GFLOP/s) or the DRAM roof (51.2 GB/s).

![Roofline](results/roofline.png)

- **Matrix products are compute-bound.** Each is far to the right of the
  machine balance (21 to 341 FLOP per byte, against 8.6 to 15.8).
  - Small products stay well under the roof, because the overhead of each
    call is large next to the work.
  - From n = 1024 they level off at about 340 GFLOP/s: 77 % of the
    base-clock peak and 42 % of the boost-clock peak. With all cores busy, a
    15 W laptop chip cannot hold 4.2 GHz.
- **Element-wise add is memory-bound.** It does 1 FLOP per 12 bytes, 100 to
  190 times below the machine balance. The size of the data decides which
  roof it hits:
  - **0.8 MB and 12.6 MB:** the data fits in cache, so these adds go above
    the DRAM roof (191 GB/s). The DRAM roofline does not apply to them.
  - **201 MB:** the data must come from DRAM, and the add reaches only
    16 GB/s, 31 % of the theoretical peak. A likely reason is that writing
    the output also reads it into cache first, so the real traffic is about
    a third higher than the formula counts. Windows on a laptop also rarely
    gets close to the theoretical memory peak.

### Energy and carbon (`results/energy.csv`)

| Run | Time | Energy | CO2eq |
|---|---|---|---|
| training: 2 epochs, 55,000 images | 40.0 s | 0.141 Wh (507 J) | 0.089 g |
| inference: 10,000 images, one at a time | 3.8 s | 0.0136 Wh (49 J) | 0.0086 g |

One inference costs about 4.9 mJ. The 2-epoch training run costs as much as
roughly 100,000 single inferences. For a model used by many people,
inference soon outweighs training. For a model used only in a lab it
never does.

**Why these are estimates, not measurements:**

- **No real power readings.** CodeCarbon cannot read the power sensors of an
  AMD CPU on Windows. It falls back to fixed values:
  - CPU: 7.5 W, half the 15 W TDP;
  - RAM: 5.2 W, 3/8 W per GB × 13.86 GB.

  So energy here is just time × 12.7 W, and it would be the same for any
  workload of the same length.
- **No GPU.** The GeForce MX450 reports no power through NVML, which made
  CodeCarbon crash. GPU tracking is switched off (it was idle anyway).
- **Average grid.** The carbon factor, 633 g CO2eq per kWh, is a yearly
  average for Poland, not the actual mix at that hour.
- **Missing parts:** the screen, the rest of the laptop, the charger's losses
  and the embodied carbon of making the hardware.

### PyTorch against ONNX Runtime (`results/runtime_comparison.csv`)

| Runtime | p50 per round (5 rounds) | Mean of p50 | Std of p50 |
|---|---|---|---|
| PyTorch | 0.274, 0.249, 0.201, 0.275, 0.202 ms | 0.240 ms | 0.037 ms |
| ONNX Runtime | 0.054, 0.055, 0.054, 0.057, 0.055 ms | 0.055 ms | 0.001 ms |

- **Same results:** the ONNX logits match PyTorch within 7.6e-6.
- **Faster:** ONNX Runtime is 4.4 times faster (0.185 ms less per image).
- **The difference is real.**
  - It is 5 times larger than the round-to-round spread of PyTorch.
  - The ranges do not overlap: the slowest ONNX round is 0.057 ms, and the
    fastest PyTorch round is 0.201 ms.
  - Mann-Whitney p = 0.008, the smallest value possible with 5 rounds per
    side.
- **More stable:** ONNX Runtime varied by 0.001 ms between rounds and PyTorch
  by 0.037 ms. For one 28×28 image, most of PyTorch's time is Python and
  dispatch overhead. ONNX Runtime runs a pre-planned graph in C++.

## Three conclusions

1. **One number is not a benchmark.** The same model had a first call of
   3.9 ms, a p50 of 0.254 ms and a p99 of 0.328 ms. Its throughput at batch 1
   was 3.8 times lower than at batch 32. Which number is "the latency"
   depends on the question, and the cold start alone changes it 20 times.
2. **More parallel hardware only helps when there is enough work.** For one
   image, 12 threads were slower than 1. Batch 128 reached only 4.6× on
   12 threads. The roofline shows the same thing from the other side: matrix
   products use 77 % of peak, while an element-wise add is limited by memory,
   not compute.
3. **Write the rules before measuring, and report where they fail.** The
   rule written in advance said the throughput limit was batch 2. That is
   wrong, and I report it rather than quietly changing the rule. The
   runtime comparison shows the value of a protocol: with 5 alternating
   rounds, the 4.4× gain of ONNX Runtime is clearly larger than the noise.
   The CodeCarbon "energy" turned out to be time × an assumed power.

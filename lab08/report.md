# Lab 8: quantization and export

## Goal

Make the Lab 7 models smaller with INT8 quantization, by hand and with
PyTorch, export the model to ONNX and check that nothing changed on the way,
then choose a variant for each device class. Second part: the first
milestone of the individual project (data pipeline, baseline, `metrics.json`).

## Method

**Models and data.** The three trained Lab 7 CNNs on Fashion-MNIST:

- **baseline:** 1,025,866 parameters;
- **pruned:** structured, 50 % of the conv filters removed, 510,090 parameters;
- **distilled:** the student trained with the teacher, 105,866 parameters.

Test set: the official 10,000 Fashion-MNIST images. Seed 42.
CPU: Ryzen 5 5600U, PyTorch 2.3.1, ONNX Runtime 1.18.0.

**1. Quantization by hand.**

- Tensor: `fc1.weight` (320 × 3136), which holds 98 % of the baseline's
  parameters.
- Symmetric quantization with zero-point 0 and scale = max|W| / (2^(b−1) − 1),
  that is /127 for 8 bits, /7 for 4 bits and /1 for 2 bits.
- Each version is mapped to integers and back. Measured: MSE, signal-to-noise
  ratio (SQNR), the largest error, and the test accuracy of the model with the
  rebuilt fc1.
- Two scalings: one scale for the whole tensor (per-tensor) and one scale per
  output row (per-channel).

**2. Dynamic quantization.** `quantize_dynamic` on the Linear layers. Weights
are stored as INT8 and activations are quantized on the fly. Backend `fbgemm`,
because this is an x86 CPU (`qnnpack` is for ARM and Apple).

**3. Static quantization.**

- FX graph mode with the default `fbgemm` configuration: weights and
  activations are INT8.
- Calibration: 500 random training images (fixed seed).
- To test why calibration data must be real, the same model is also
  calibrated on 500 uniform-noise images and on 500 black images.

**4. ONNX.**

- The fp32 baseline is exported with `torch.onnx.export` at opset 17, with a
  dynamic batch axis, and checked with `onnx.checker`.
- The logits of PyTorch and ONNX Runtime are compared on all 10,000 test
  images. The limit is 1e-4.

**5. One table for all variants.**

- Variants: baseline, pruned and distilled (all fp32), dynamic and static
  quantization of the baseline, pruned + static, distilled + static, and the
  baseline in ONNX Runtime.
- Size: the saved state dict (for ONNX, the .onnx file).
- Latency: all variants are timed in the same loop, called in turn, so a
  change in CPU speed hits all of them equally. Median of 300 rounds at
  batch 1 and of 40 rounds at batch 128.

**6. Project milestone.** See the project section below and `project/`.

## Results

### 1. Quantization by hand (`results/manual_quantization.csv`)

| Bits | Scaling | Levels used | MSE | SQNR | Test accuracy |
|---|---|---|---|---|---|
| 8 | per-tensor | 225 of 255 | 4.75e-7 | 33.3 dB | 91.11 % |
| 8 | per-channel | 255 of 255 | 1.38e-7 | 38.6 dB | 91.10 % |
| 4 | per-tensor | 14 of 15 | 1.48e-4 | 8.3 dB | 91.10 % |
| 4 | per-channel | 15 of 15 | 4.52e-5 | 13.5 dB | 91.06 % |
| 2 | per-tensor | 3 of 3 | 9.82e-4 | 0.1 dB | 60.11 % |
| 2 | per-channel | 3 of 3 | 8.48e-4 | 0.7 dB | 79.25 % |

The fp32 model scores 91.10 %.

- **Per-channel scaling helps at every bit width.** At 8 bits it cuts the MSE
  3.5 times, because rows with small weights get their own finer scale. With
  one scale for the whole tensor, only 225 of the 255 levels are used.
- **fc1 tolerates 4 bits.** The signal-to-noise ratio falls to 8 to 14 dB,
  yet the accuracy does not move.
- **2 bits breaks the layer:** every weight becomes −s, 0 or +s. Per-channel
  scaling still keeps 79 % against 60 %.

### 2-3. PyTorch quantization (`results/variants.csv`, `results/calibration_data.csv`)

| Variant | Accuracy | Size | Batch 1 | Batch 128 |
|---|---|---|---|---|
| baseline (fp32) | 91.10 % | 4,009.9 KB | 0.723 ms | 27.17 ms |
| dynamic quant | 91.09 % | 1,062.0 KB | 0.776 ms | 16.32 ms |
| static quant | 90.99 % | 1,019.4 KB | 0.990 ms | 11.37 ms |

- **Size:** both quantized versions are about 4 times smaller, as expected
  from 32 → 8 bits.
- **Accuracy:** the loss is at most 0.11 points.
- **Latency:** INT8 is faster only with large batches (static: 2.4× faster at
  batch 128). At batch 1 both quantized versions are slower than fp32. For one
  small image, the cost of converting activations to INT8 and back is larger
  than what the INT8 matrix product saves.

**Calibration data for static quantization:**

| Calibration set (500 images) | Test accuracy |
|---|---|
| real training images | 90.99 % |
| uniform noise | 91.00 % |
| black images | 83.98 % |

Calibration only records the range of every activation, and the INT8 scales
are set from those ranges.

- **Black images** give an input of one constant value. The recorded ranges
  are far too narrow, so real activations are clipped and the model loses
  7 points.
- **Uniform noise** did as well as real images here. After normalisation it
  spans exactly the same input range as real pixels (−0.81 to 2.02), and in a
  network this small the activation ranges follow the input range.

So calibration data must cover the ranges that real data produces. Real
images are the safe way to guarantee this. Noise working here is a lucky
case, not a rule.

### 4. ONNX (`results/onnx_check.csv`)

| Opset | Max abs logit difference | Within 1e-4 | PyTorch accuracy | ONNX Runtime accuracy | File |
|---|---|---|---|---|---|
| 17 | 7.6e-6 | yes | 91.10 % | 91.10 % | 4,008.7 KB |

ONNX Runtime ran the same fp32 model in 0.257 ms at batch 1, against
0.723 ms in PyTorch: 2.8 times faster with no change to the model.

### 5. All variants (`results/variants.csv`, `results/variants.png`)

| Variant | Parameters | Accuracy | Size | Batch 1 | Batch 128 |
|---|---|---|---|---|---|
| baseline (fp32) | 1,025,866 | 91.10 % | 4,009.9 KB | 0.723 ms | 27.17 ms |
| pruned (fp32) | 510,090 | 92.30 % | 1,995.2 KB | 0.504 ms | 7.84 ms |
| distilled (fp32) | 105,866 | 89.83 % | 416.2 KB | 0.412 ms | 6.65 ms |
| dynamic quant | 1,025,866 | 91.09 % | 1,062.0 KB | 0.776 ms | 16.32 ms |
| static quant | 1,025,866 | 90.99 % | 1,019.4 KB | 0.990 ms | 11.37 ms |
| pruned + static quant | 510,090 | 92.17 % | 514.9 KB | 0.891 ms | 5.22 ms |
| distilled + static quant | 105,866 | 89.87 % | 115.4 KB | 0.869 ms | 5.22 ms |
| baseline, ONNX Runtime (fp32) | 1,025,866 | 91.10 % | 4,008.7 KB | 0.257 ms | 6.77 ms |

![Accuracy against latency and size](results/variants.png)

The pruned model scores higher than the baseline because, in Lab 7, it was
fine-tuned for 3 more epochs.

**Which variant for which device:**

- **Cloud:** pruned + static quant. At batch 128 it ties with distilled +
  static quant as the fastest PyTorch variant (5.22 ms), and it is 2.3 points
  more accurate (92.17 %). In the cloud, requests are batched and memory is
  not the limit.
- **Edge (a small CPU box, one request at a time):** pruned (fp32). It is the
  most accurate (92.30 %) and the fastest in PyTorch at batch 1 after the
  distilled model. Exporting it to ONNX Runtime should make it faster still,
  as it did for the baseline, but I did not measure that.
- **Mobile:** pruned + static quant: 515 KB at 92.17 %. Phone chips and NPUs
  are built for INT8. On this x86 CPU INT8 is slower at batch 1, so the
  latency has to be measured again on a phone with `qnnpack`.
- **TinyML:** distilled + static quant. It is the only variant small enough
  for a microcontroller's flash (115 KB) and is fully INT8, at 89.87 %.

## Project milestone (task 6)

Everything is in `project/`. Run it with `pipeline.py`, then
`train_baseline.py`, then `measure_latency.py`. The data and the trained
weights stay in `data/` and are not committed; only their hashes are.

**Data.** Squat Dataset (Teng, Zenodo 2025, CC BY 4.0), as planned in the
approved proposal. It has 3,806 side-view photos in three classes: good, bad
back, bad heel. The official split is kept: 2,837 training and 969 test
photos. Access to Fitness-AQA, the main dataset in the proposal, has not
been granted yet.

**Pipeline** (in the style of Lab 4, settings in `project/config.yaml`):

1. **Ingestion:** the zip's size and MD5 are checked against the Zenodo
   record.
2. **Validation:** class counts, decoding, image size, exact duplicates and
   near-duplicates between train and test. See
   `project/results/validation_report.md`.
3. **Pose:** MediaPipe Pose Landmarker Lite finds 33 body keypoints in every
   photo.
4. **Features:** 75 per frame. The person is mirrored to face right, and the
   coordinates are centred on the hips and scaled by torso length. 9 joint
   angles are added (knee, hip, ankle, trunk lean, heel lift and others).
5. **Output:** the feature table and its SHA256.

**Validation findings:**

- **Duplicates:** none exact, and no test photo is a near-duplicate of a
  training photo (median 19 of 64 hash bits apart).
- **Missing poses:** the pose model found a body in 3,782 of 3,806 photos.
  All 24 misses are bad-back photos, where the person is bent far forward.
- **Image size:** 2,725 photos are 1072×1080, not square as the dataset
  description says. The pipeline corrects the x axis for this.

**Validation split: one held-out person.**

- **Why:** the photos are consecutive video frames, so any split inside one
  person's clips puts near-identical frames on both sides. Contact sheets of
  every 25th frame show about nine recording sessions in training, and three
  other people in test.
- **The split:** all frames of one man (green shirt, 669 frames, all three
  classes) form the validation set.
- **First attempt:** the last 20 % block of each class contained people who
  were also in training. Logistic regression then scored 0.998 on validation.
  On the held-out person it scored 0.976, and on test 0.840.
- **What this means:** even the held-out person is easier than the test
  people, so validation scores here are optimistic.

**Baselines** (test set, 966 photos with a pose; `project/results/baseline_comparison.csv`):

| Model | Val macro-F1 | Test macro-F1 | F1 good | F1 bad back | F1 bad heel |
|---|---|---|---|---|---|
| majority class | 0.164 | 0.162 | 0.486 | 0.000 | 0.000 |
| logistic regression, 9 angles | 0.927 | 0.797 | 0.679 | 0.890 | 0.823 |
| logistic regression, 75 features | 0.976 | 0.840 | 0.739 | 0.953 | 0.827 |
| **MLP 75-64-32-3** | 0.997 | **0.843** | 0.734 | 0.973 | 0.823 |

- **Chosen baseline:** the MLP. It is the network that later gets pruned,
  quantized and exported. It has 7,043 parameters and is 29.8 KB in fp32.
- **On all 969 test photos:** when no pose is found, the frame counts as
  "good" (the coach stays silent). Macro-F1 is then 0.840.
- **Main error:** 122 of the 310 good test photos are called "bad heel". Bad
  back is almost always caught (F1 0.97).

**Deployment budget** (`project/results/latency.json`):

- **Latency:** within the budget. On one CPU core, plugged in, the median is
  21.7 ms per frame, against a budget of 50 ms. The pose model takes 21.2 ms
  of it; features and the classifier take 0.54 ms.
- **Size:** over the budget. The pose model alone is 5.5 MB (5,777,746
  bytes), against a budget of 5 MB (5,242,880 bytes). This is the risk named
  in the proposal.
  The classifier cannot fix it, so the next step is a smaller pose model or
  an INT8 version of it.

## Three conclusions

1. **Quantization makes the model 4 times smaller, but faster only when
   batched.** INT8 cost at most 0.11 accuracy points and cut the size from
   4.0 MB to 1.0 MB. But at batch 1 on this CPU it was slower than fp32. The
   biggest latency gain came from no quantization at all: the same fp32
   model in ONNX Runtime ran 2.8 times faster than in PyTorch.
2. **Calibration needs the right ranges, not necessarily the right
   pictures.** Black images cost 7 points because they recorded
   ranges that were far too narrow. Noise with the same range as real pixels
   lost nothing. Real data is still the safe choice, because only real data
   is guaranteed to have real ranges.
3. **In the project, how the data is split matters more than the model.**
   Splitting by frame blocks gave a validation score of 0.998. Holding out a
   whole person gave 0.976, and the test people gave 0.84. Swapping logistic
   regression for an MLP changed the test score by only 0.003.

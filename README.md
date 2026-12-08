# Machine learning labs

## Lab 1: environment and first system measurements

Logistic regression and random forest on Breast Cancer Wisconsin: test
accuracy, training time, single-sample latency, model size and peak memory,
and which device class (Cloud, Edge, Mobile, TinyML) each model fits.

```powershell
python lab01/src/print_versions.py
python lab01/src/lab1.py
```

See `lab01/report.md`.

## Lab 2: neural network from scratch

A NumPy implementation of a classifier for the scikit-learn digits dataset.
The network has two ReLU hidden layers and a softmax output. The experiment
compares widths 16 and 64 and learning rates 0.001, 0.01 and 0.1.

## Environment and run

The course specifies Python 3.11.8. The complete course version list is in
`requirements.txt`. Its pins conflict: `mlflow==2.14.1` requires `pyarrow<16`,
while the list pins `pyarrow==16.1.0`. A normal installation of the complete
list fails dependency resolution. The existing environment runs Lab 2, but
`pip check` reports this conflict in `lab02/results/environment_check.txt`.

For running only Lab 2 in a new environment, install its three direct dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy==1.26.4 scikit-learn==1.5.0 matplotlib==3.9.0
python lab02/src/print_versions.py
python lab02/src/lab2.py
```

The script writes gradient checks, per-epoch logs, accuracy, timing and a loss
plot to `lab02/results/`. Timing depends on the machine and NumPy configuration.
See `lab02/report.md` for the results and limitations.

`print_versions.py` lists every course package. In an environment with only the
three Lab 2 dependencies, other course packages can be reported as missing.

## Lab 3: architectures and their costs

MLP, CNN and a small patch-attention model trained on Fashion-MNIST in PyTorch,
compared by accuracy, parameters, FLOPs and inference latency. Fashion-MNIST
is downloaded to `data/` on the first run (the folder is not committed).

```powershell
python lab03/src/print_versions.py
python lab03/src/lab3.py
```

Results, plots and the FLOP comparison are written to `lab03/results/`.
See `lab03/report.md`.

## Lab 4: data pipeline and quality

A leakage-free pipeline for UCI Adult: ingestion, schema validation, cleaning
fitted on the training set only, derived features, label-quality audit and a
SHA256 of the processed data. Settings are in `lab04/config.yaml`. The raw and
processed data go to `data/` (not committed).

It needs the course environment from `requirements.txt` (pandas, scikit-learn,
joblib, and PyYAML, which comes with it as a dependency). One command runs the
whole pipeline:

```powershell
python lab04/src/pipeline.py
```

See `lab04/report.md` and `lab04/data_card.md`.

## Lab 5: frameworks and automatic differentiation

A scalar autograd engine (`lab05/src/engine.py`) checked against PyTorch
autograd and numerical gradients, a 2-8-1 network trained on make_moons with
both, and PyTorch graph inspection, eager vs traced timings and tensor
contiguity. `torch.compile` is not available on Windows with PyTorch 2.3.1, so
the comparison uses `torch.jit.trace`.

```powershell
python lab05/src/print_versions.py
python lab05/src/lab5.py
```

The full run takes about 5 minutes, mostly the engine training (one run for the
comparison, then one warm-up and 5 timed runs).
See `lab05/report.md`.

## Lab 6: training pipelines and project proposal

The Lab 3 CNN trained by one YAML-driven script with seed, per-epoch checkpoints
(exact resume) and MLflow tracking, plus studies of profiling, num_workers, batch
size, optimizers and learning-rate schedules, and gradient accumulation. The
individual project proposal is `lab06/proposal.md`.

```powershell
python lab06/src/train.py --config lab06/config.yaml
python lab06/src/experiments.py
mlflow ui --backend-store-uri lab06/mlruns
```

`experiments.py` runs all studies (about 50 minutes on a laptop CPU) and skips
the ones whose results already exist; `--fresh` starts again. Checkpoints go to
`data/lab06/` (not committed). See `lab06/report.md`.

## Lab 7: compression: pruning and distillation

An oversized CNN (1.03M parameters) on Fashion-MNIST compressed with global,
layer-wise and structured magnitude pruning, and a 106k-parameter student trained
with and without knowledge distillation (T=4, alpha=0.5). Compares accuracy,
size (dense and sparse formats), latency, FLOPs and estimated energy.

```powershell
python lab07/src/print_versions.py
python lab07/src/lab7.py
```

A full run takes about 40 minutes on a laptop CPU. Trained weights are cached in
`data/lab07/` (not committed); `--fresh` retrains everything. See `lab07/report.md`.

## Lab 8: quantization and export

The Lab 7 models quantized by hand (8, 4 and 2 bits, per-tensor and
per-channel), with PyTorch dynamic and static INT8 quantization (`fbgemm`),
and exported to ONNX (checked against PyTorch within 1e-4). One table compares
accuracy, size and latency of all variants and picks one for Cloud, Edge,
Mobile and TinyML. Task 6 is the first project milestone (see `project/`).

```powershell
python lab08/src/print_versions.py
python lab08/src/lab8.py
```

Needs the trained Lab 7 weights in `data/lab07/`. ONNX files go to
`data/lab08/` (not committed). See `lab08/report.md`.

## Lab 9: benchmarking

A benchmark of the Lab 3 CNN on the laptop CPU, run by a protocol written
before measuring (`lab09/protocol.md`): latency percentiles and cold start,
throughput against batch size, thread scaling, a roofline experiment
(matrix products and element-wise add), CodeCarbon energy estimates, and
PyTorch against ONNX Runtime over 5 alternating rounds.

```powershell
python lab09/src/print_versions.py
python lab09/src/lab9.py
```

Run it plugged in with other apps closed; it takes about 2 minutes. Needs the
Lab 6 checkpoint in `data/lab06/`. See `lab09/report.md`.

## Lab 10: deployment and MLOps

The pruned Lab 7 CNN (92.30 % in Lab 8) served as a REST API, with tests,
CI, a load test, request logging, drift detection and a retraining policy.

- `lab10/service/`: FastAPI app. The model loads once at startup;
  `POST /predict` takes `{"image": 28 x 28 values in [0, 1]}` and returns 10
  class probabilities; `GET /health`; `GET /drift`. Bad input gets a 400
  with the reason. Every request is one line in `lab10/logs/requests.jsonl`.
- `lab10/tests/`: preprocessing, API, regression gate (accuracy on fixed
  1000 test images at least 90.30 %), monitoring and policy tests.
- `.github/workflows/lab10.yml`: runs the tests on every push.

```powershell
cd lab10
pip install -r requirements-loadtest.txt
pytest -v
python scripts/offline_latency.py
python scripts/run_loadtest.py
python scripts/simulate_drift.py
uvicorn service.app:app --port 8010
```

`scripts/make_artifacts.py` rebuilt `lab10/artifacts/` from the Lab 7
checkpoint and the Fashion-MNIST data in `data/`; the artifacts are
committed, so the steps above need neither. See `lab10/report.md`.

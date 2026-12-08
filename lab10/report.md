# Lab 10: deployment and MLOps

## Goal

Turn the final model of Labs 7-8 into a small service that could run in
production, and check what happens around it:

- a REST API that loads the model once and rejects bad input with a clear 400;
- tests that run on every push, including an accuracy gate;
- latency under load, compared with the offline numbers of Lab 9;
- a log of every request, a drift check, and a rule for when to retrain;
- the hidden technical debt this setup carries.

## Method

**Model artifact.** The structurally pruned Lab 7 CNN (`structured_0.5.pt`):
conv 1→16, conv 16→32, linear 1568→320, linear 320→10, 510,090 parameters,
fp32. Lab 8 measured 92.30 % on the 10,000 Fashion-MNIST test images, the
best of all Lab 8 variants, and picked it for a device that serves one
request at a time, which is what this service does. `scripts/make_artifacts.py` copied it
to `artifacts/model.pt` and wrote `artifacts/model_meta.json` with the weights'
SHA-256, the schemas, the Lab 8 accuracy and the regression threshold.

- **Input:** `{"image": [...]}`, 28 rows of 28 grayscale values, float32,
  already scaled to [0, 1] (pixel / 255).
- **Preprocessing inside the service:** (x − 0.2860) / 0.3530, the training
  normalisation of Labs 6-8. The client never sees it.
- **Output:** `prediction`, `label`, `confidence` and 10 `probabilities`
  that sum to 1, plus `model_version` (the first 12 characters of the hash).

**Service** (`service/`). FastAPI 0.111, served by Uvicorn 0.30, one worker.

- The model, the drift reference and the logger are created once, in the
  app's lifespan, when the server starts. PyTorch runs on 1 thread per
  request, because the server already runs requests in parallel threads.
- `POST /predict` checks the row count, the length of every row, that all
  values are finite numbers, and the range [0, 1]. A failure returns 400
  with the reason, for example "row 0 must have 28 values, got 20" or
  "image values must be in [0, 1] (pixel / 255), got min 0, max 300".
- A body without `image`, or a body that is not JSON, also gets a 400 with
  the reason, not FastAPI's default 422.
- `GET /health` reports that the model is loaded and its version.
  `GET /drift` runs the drift check on the last 500 answered requests.

**Tests** (`tests/`, 53 tests, pytest 8.2).

- **Preprocessing (17):** valid input, every kind of bad shape and value,
  the output shape, the normalisation, the input hash, and that the serving
  constants equal the ones in the Lab 8 training code.
- **API (14):** health, a correct answer with 10 probabilities, 17 of 20
  known images classified right, the 400s, the request log, and `/drift`
  with too few requests. They use FastAPI's TestClient against the real app
  with the real model and a temporary log folder.
- **Regression (4):** a fixed set of 1000 test images (seed 42, saved in
  `artifacts/test_1000.npz`) must reach at least 92.30 − 2 = 90.30 %. The
  test also checks that the image set and the weights match their stored
  hashes, so the gate cannot pass by changing what it measures.
- **Monitoring (6) and policy (12):** KS and PSI on known cases, the logger
  under 8 threads, the alert file, and every branch of the retraining rule.

**CI.** `.github/workflows/lab10.yml` runs on every push to any branch:
Ubuntu, Python 3.11, `pip install -r lab10/requirements.txt` (CPU build of
PyTorch 2.3.1), then `pytest -v`.

**Load test.** Locust 2.28, headless, closed loop with no wait: N users each
send a request and send the next one as soon as the answer arrives. N = 1,
10, 50 and 100, 40 seconds each. For every level a fresh server is started
with its own log folder and gets 20 warm-up requests first. Request bodies
are the fixed 1000 test images. Two views of latency:

- **client:** Locust's end-to-end time, with HTTP, JSON and queueing.
  Locust stores times in whole milliseconds, and in steps of 10 ms above
  100 ms;
- **server:** `latency_ms` from the request log, the time inside the
  `/predict` handler (validation, normalisation, forward pass, softmax).

**Offline baseline** (`scripts/offline_latency.py`). The Lab 9 method:
`perf_counter` around one call, batch 1, warm-up calls not recorded. There
were 10 warm-up and 1000 recorded calls, instead of Lab 9's 100, so that
p99 rests on 10 samples. It measured the forward pass alone and the whole
handler without HTTP, with 1 thread and with the default 6.

**Monitoring.**

- **Request log:** every `/predict` call, answered or rejected, is one JSON
  line in `logs/requests.jsonl`. It holds the time, status, SHA-256 of the
  input, prediction, confidence, latency and the image's mean pixel value.
  Writes are under a lock, because requests run in parallel threads.
- **Drift feature:** the mean pixel value of each image. The reference is
  the same feature on the 55,000 training images of Labs 6-8, kept in
  `artifacts/reference.json` as a 5000-value sample plus the 10 decile bins.
- **Drift test:** the last 500 answered requests against the reference,
  with a two-sample KS test (`scipy.stats.ks_2samp`) and with PSI over the
  training deciles. Alert if KS p < 0.01 or PSI > 0.2. There is no verdict
  below 100 requests. An alert is written to `logs/alerts.jsonl` and logged
  as a WARNING.
- **Simulation** (`scripts/simulate_drift.py`): through the real service,
  test images 0-499 unchanged, then a drift check, then images 500-999 with
  +0.2 added to every pixel (clipped to 1), as if a brighter camera or
  background reached the service, then a second check. After that, two
  offline sweeps over the size of the shift (brighter, and lower contrast),
  and a simulated week where the drift starts on day 3.

**Environment and deviation.** AMD Ryzen 5 5600U (6 cores / 12 threads),
Windows 11, Python 3.11.8, PyTorch 2.3.1 CPU. Unlike Lab 9, the laptop ran
on battery (36-37 % when checked), so the CPU may have been slowed, and Locust
shared the same CPU with the server. Absolute times are therefore an upper
bound. Both the offline and the load numbers were taken in the same state,
so they can be compared with each other.

## Results

**Tests.** 53 of 53 pass locally (`results/pytest_local.txt`). Accuracy on
the fixed 1000 images is 92.20 % against the threshold of 90.30 %.

A deliberate fault: the serving normalisation changed to (x − 0.5) / 0.5.
The model still answered every request with plausible probabilities, but
its accuracy fell to 88.80 %. Two tests failed: the regression gate and the
check that the serving constants match training. This fault is the failing
CI run; it lives on its own branch, so `main` stays correct.

CI runs on GitHub Actions (workflow `lab10-tests`, Ubuntu, Python 3.11.18):

| Run | Commit | Result |
|---|---|---|
| [#1, passing](https://github.com/optimusprime263/machinelearninglabs/actions/runs/48112480813) | `8e6c7e0` on `main`, the Lab 10 commit | success in 53 s: 53 tests collected, all passed |
| [#2, deliberately failing](https://github.com/optimusprime263/machinelearninglabs/actions/runs/48112520704) | `57c4512` on branch `lab10-ci-fail-demo`: normalisation set to (x − 0.5) / 0.5 | failure in 52 s: 2 failed, 51 passed; accuracy 0.888 < 0.903, and constants (0.286, 0.353) ≠ (0.5, 0.5) |

On Linux the failing run printed the same 88.80 % as the local run on
Windows.

**Offline baseline** (`results/offline_latency.json`), ms:

| Path | Threads | p50 | p95 | p99 |
|---|---|---|---|---|
| forward pass | 1 | 0.665 | 1.194 | 1.305 |
| forward pass | 6 | 0.582 | 0.845 | 0.991 |
| whole handler, no HTTP | 1 | 1.537 | 1.688 | 1.822 |
| whole handler, no HTTP | 6 | 0.923 | 1.267 | 1.321 |

For comparison:

- **Lab 9** measured the smaller Lab 3 CNN (20,490 parameters) at p50
  0.254, p95 0.302 and p99 0.328 ms.
- **Lab 8** measured this pruned model at 0.504 ms at batch 1.

**Load test** (`results/loadtest.csv`, raw Locust stats in
`results/locust/`). No request failed at any level.

| Users | Requests | Req/s | Client p50 | Client p95 | Client p99 | Server p50 | Server p95 | Server p99 |
|---|---|---|---|---|---|---|---|---|
| 1 | 7188 | 189.2 | 5 | 5 | 6 | 1.30 | 1.78 | 1.91 |
| 10 | 9674 | 253.1 | 37 | 48 | 70 | 10.01 | 15.12 | 18.36 |
| 50 | 10265 | 268.9 | 180 | 210 | 240 | 9.72 | 15.49 | 19.18 |
| 100 | 10340 | 271.2 | 360 | 410 | 670 | 9.66 | 15.36 | 18.98 |

All times are in ms.

- **One user:** the handler takes 1.30 ms p50, as offline (1.54). The client
  waits 5 ms. So about 3.7 ms of every request is HTTP, parsing a JSON body
  of 784 numbers, and Locust itself. That is 7.5 times the offline forward
  pass and 20 times the Lab 9 p50.
- **Ten users and more:** throughput stops at about 270 requests per
  second. Mean latency then equals users divided by throughput (Little's
  law): 10 / 253.1 = 39.5 ms against the measured mean of 38.9; 100 / 271.2
  = 368.7 ms against 368.7. The extra latency is time spent waiting in the
  queue.
- **Server time** rises from 1.3 to about 10 ms at 10 users and then stays
  there. With many requests in parallel threads of one Python process, each
  handler also waits for the interpreter lock.

**Drift demonstration** (`logs/`, `results/drift_demo.json`).

| Phase | Requests | Mean pixel | KS p | PSI | Alert | Accuracy |
|---|---|---|---|---|---|---|
| training reference | 55,000 | 0.286 | | | | |
| normal, images 0-499 | 500 | 0.292 | 0.294 | 0.019 | no | 93.2 % |
| +0.2, images 500-999 | 500 | 0.472 | 1.1e-131 | 3.68 | **yes** | 87.4 % |

The same images 500-999 without the shift score 91.2 %, so the shift costs
3.8 points. The alert is line 1 of `logs/alerts.jsonl`, and in
`logs/drift_demo.log` it reads: "WARNING lab10.monitoring: DRIFT ALERT:
KS p = 1.06e-131 < 0.01; PSI = 3.683 > 0.2".

**How big a shift each test notices** (images 0-499, offline):

| Brighter by | KS p | PSI | Alert | Accuracy |
|---|---|---|---|---|
| 0 | 0.29 | 0.019 | no | 93.2 % |
| 0.01 | 0.0097 | 0.045 | yes (KS) | 93.2 % |
| 0.02 | 3.8e-5 | 0.097 | yes (KS) | 93.2 % |
| 0.05 | 1.0e-16 | 0.326 | yes | 93.2 % |
| 0.1 | 1.1e-46 | 1.28 | yes | 92.2 % |
| 0.2 | 4.5e-130 | 3.73 | yes | 91.4 % |
| 0.3 | 2.1e-262 | 5.99 | yes | 86.2 % |

Lower contrast (every pixel × (1 − s)) first alerts at s = 0.1 (KS p
0.003, PSI 0.087), with no loss of accuracy. At s = 0.3 the accuracy is
91.2 %.

**Retraining policy** (`service/policy.py`). Retrain when either:

- **Drift:** the drift check raised an alert on each of the last 3
  calendar days;
- **Accuracy:** on newly labelled data, the accuracy is more than 5 points
  below the accepted 92.30 %, that is under 87.30 %.

"5 %" is read as percentage points; read as 5 % of 92.30 % it would mean
87.69 %. One day of drift is not enough, because one unusual batch should
not start a retraining that costs compute and a new round of tests. In the
simulated week (drift from day 3), the alert fires on days 3 to 7, and the
rule asks for retraining on day 5.

**Two sources of hidden technical debt.**

1. **Preprocessing and architecture are copied, not shared**
   (training-serving skew).
   - **What is copied:** the normalisation constants live in
     `lab08/src/lab8.py` (training) and again in `service/preprocessing.py`
     (serving). The CNN class is copied from `lab08/src/models.py` into
     `service/model.py`.
   - **Why it is dangerous:** nothing in the code ties them together. If
     one side changes, the service keeps answering with confident
     probabilities and no error. The fault test above shows the cost:
     88.80 % instead of 92.20 %, with every response looking normal.
   - **What guards it now:** two tests, the constants check and the
     accuracy gate.
   - **The real fix:** ship the preprocessing inside the artifact (a
     TorchScript or ONNX graph that starts with the normalisation), or keep
     one package that training and serving both import.
2. **The monitoring rests on frozen data and hand-picked numbers**
   (data dependencies and configuration debt).
   - **Frozen artifacts:** the drift reference, the 1000-image regression
     set and the 90.30 % threshold all belong to one model and one training
     set. After a retrain they must be rebuilt together, and only the
     script `make_artifacts.py` and the stored hashes link them.
   - **Hand-picked numbers:** the window of 500, the 100-request minimum,
     p < 0.01, PSI > 0.2 and the 3 days were chosen by hand.
   - **What the sweep shows:**
     - KS on 500 requests fires at +0.01 brightness (2.5 grey levels),
       which costs no accuracy. In production that means alerts nobody
       acts on.
     - One brightness feature misses drift that keeps the brightness the
       same, for example a new kind of clothing.
   - **Labels the system does not collect:** the accuracy trigger needs
     labelled production data, which nothing collects. The log keeps the
     input hash, not the image, so the data cannot be labelled afterwards
     either.

**Commit.** All of `lab10/` is committed except `logs/loadtest/` (about
37,500 lines of load-test request logs; the summaries are in `results/`).
Docker was optional and is not used.

**Project milestone (deployed prototype).** This service is the deployed
prototype of the lab model: it runs locally and is tested on every push.
The individual project, the squat coach, runs as a local web app on the
laptop and the phone. It is not hosted publicly, because its form model is
trained on Fitness-AQA and is not redistributed.

## Three conclusions

1. **The model is the small part of the cost.** One request takes 5 ms at
   the client, of which 0.67 ms is the forward pass and 1.3 ms the whole
   handler. The rest is HTTP and JSON. Under load, one Python process tops
   out at about 270 requests per second, and beyond that adding users only
   adds queueing time (from 10 users on, Little's law matches the measured
   mean to within 2 %). Speeding up the
   model, as in Labs 7-9, would barely change the served latency. More
   worker processes, or a binary input format instead of 784 JSON numbers,
   would.
2. **A wrong preprocessing step fails silently; only tests catch it.** With
   the wrong normalisation the service answered every request with
   plausible probabilities, at 3.4 points lower accuracy. The two tests that
   caught it, the constants check and the fixed-set accuracy gate, are the
   reason CI is worth having for a model, and not only for code.
3. **Drift tests detect change, not harm.** On 500 requests, KS fires at a
   brightness shift that costs no accuracy, while PSI > 0.2 starts at +0.05,
   and accuracy only falls past the 5-point limit at about +0.3. Hence the
   policy: drift alerts must persist for 3 days before a retrain, and the
   accuracy rule exists as well. That rule only works once someone labels a
   sample of production requests, which is the next thing this service
   would need.

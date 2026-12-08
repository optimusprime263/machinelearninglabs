"""Lab 10: the inference service.

Run from lab10/:  uvicorn service.app:app --port 8010
- GET  /health   -> the service is up and the model is loaded;
- POST /predict  -> {"image": 28 x 28 values in [0, 1]} -> 10 class probabilities;
- GET  /drift    -> drift check on the last 500 answered requests.
The model is loaded once, when the server starts (lifespan), not per request.
Logs go to $LAB10_LOG_DIR (default lab10/logs): requests.jsonl and alerts.jsonl.
"""
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .model import CLASSES, load_model
from .monitoring import RequestLogger, load_reference, run_check
from .preprocessing import InputError, input_hash, to_batch, validate_image

LAB10 = Path(__file__).resolve().parents[1]
ARTIFACTS = LAB10 / "artifacts"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # one request is one image: Lab 9 measured at most 1.3x from more threads at batch 1, and
    # the server already runs requests in parallel threads, so each inference gets one thread
    torch.set_num_threads(int(os.environ.get("LAB10_TORCH_THREADS", "1")))
    meta = json.loads((ARTIFACTS / "model_meta.json").read_text())
    app.state.model = load_model(ARTIFACTS / meta["weights_file"])
    app.state.version = meta["weights_sha256"][:12]
    app.state.reference = load_reference(ARTIFACTS / "reference.json")
    app.state.log_dir = Path(os.environ.get("LAB10_LOG_DIR", LAB10 / "logs"))
    app.state.logger = RequestLogger(app.state.log_dir / "requests.jsonl")
    yield


app = FastAPI(title="Fashion-MNIST classifier (Lab 10)", lifespan=lifespan)


class PredictRequest(BaseModel):
    image: list


class PredictResponse(BaseModel):
    prediction: int
    label: str
    confidence: float
    probabilities: list[float]
    model_version: str


@app.exception_handler(RequestValidationError)
async def bad_body(request: Request, exc: RequestValidationError):
    """A body that is not {"image": [...]} is a client error: 400 with what was wrong, and logged."""
    errors = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
    detail = "request body must be JSON {\"image\": 28 x 28 values in [0, 1]}; " + "; ".join(errors)
    if request.url.path == "/predict":
        request.app.state.logger.write({"status": 400, "error": detail})
    return JSONResponse(status_code=400, content={"detail": detail})


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": app.state.model is not None, "model_version": app.state.version}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    start = time.perf_counter()
    try:
        image = validate_image(req.image)
    except InputError as err:
        app.state.logger.write({"status": 400, "error": str(err),
                                "latency_ms": round(1000 * (time.perf_counter() - start), 4)})
        raise HTTPException(status_code=400, detail=str(err)) from None
    with torch.inference_mode():
        probs = torch.softmax(app.state.model(to_batch(image)), dim=1)[0]
    k = int(probs.argmax())
    latency = 1000 * (time.perf_counter() - start)
    app.state.logger.write({
        "status": 200, "input_hash": input_hash(image), "prediction": k,
        "confidence": round(float(probs[k]), 6), "latency_ms": round(latency, 4),
        "mean_pixel": round(float(image.mean()), 6),
    })
    return PredictResponse(prediction=k, label=CLASSES[k], confidence=float(probs[k]),
                           probabilities=[float(p) for p in probs], model_version=app.state.version)


@app.get("/drift")
def drift():
    return run_check(app.state.log_dir, app.state.reference)

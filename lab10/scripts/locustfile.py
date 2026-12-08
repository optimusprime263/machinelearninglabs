"""Locust load test for POST /predict.

Each simulated user sends one request, waits for the answer, and sends the next at once
(closed loop, no think time), so the number of users is the number of requests in flight.
The bodies are the fixed 1000 test images, serialised to JSON once before the test.
Run through scripts/run_loadtest.py, which starts the server and loops over 1, 10, 50, 100 users.
"""
import json
import random
from pathlib import Path

import numpy as np
from locust import constant, task
from locust.contrib.fasthttp import FastHttpUser

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
_images = np.load(ARTIFACTS / "test_1000.npz")["images"].astype(np.float32) / 255.0
BODIES = [json.dumps({"image": x.tolist()}).encode() for x in _images]
HEADERS = {"content-type": "application/json"}


class Client(FastHttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        with self.client.post("/predict", data=random.choice(BODIES), headers=HEADERS,
                              catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"status {r.status_code}")

"""Baseline (tabular): serve the exported model over HTTP behind an API key, as the platform's prediction API does.

Usage: MODEL_DIR=out API_KEY=... uvicorn tabular_serve:app
"""

import json
import os
import pathlib

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Header, HTTPException

MODEL_DIR = pathlib.Path(os.environ["MODEL_DIR"])
MANIFEST = json.loads((MODEL_DIR / "model.json").read_text())
SESSION = ort.InferenceSession(str(MODEL_DIR / "model.onnx"))
app = FastAPI()


@app.post("/predict")
def predict(rows: list[dict[str, float]], authorization: str = Header(default="")) -> list[dict]:
    if authorization != f"Bearer {os.environ['API_KEY']}":
        raise HTTPException(status_code=401, detail="Invalid API key")
    missing = [c for c in MANIFEST["columns"] if any(c not in row for row in rows)]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing columns: {missing}")
    x = np.array([[row[c] for c in MANIFEST["columns"]] for row in rows], dtype=np.float32)
    probabilities = SESSION.run(None, {"input": x})[1]
    return [
        {"label": MANIFEST["classes"][int(np.argmax(p))], "confidence": float(np.max(p))}
        for p in probabilities
    ]

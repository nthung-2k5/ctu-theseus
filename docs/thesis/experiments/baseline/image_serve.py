"""Baseline (image): serve the exported model over HTTP behind an API key. The server has to repeat the training
preprocessing itself (shorter edge, centre crop, mean and std) and name the classes in the trained order.

Usage: MODEL_DIR=out API_KEY=... uvicorn image_serve:app
"""

import io
import json
import os
import pathlib

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from PIL import Image

MODEL_DIR = pathlib.Path(os.environ["MODEL_DIR"])
MANIFEST = json.loads((MODEL_DIR / "model.json").read_text())
SESSION = ort.InferenceSession(str(MODEL_DIR / "model.onnx"))
app = FastAPI()


def preprocess(image: Image.Image) -> np.ndarray:
    size = MANIFEST["size"]
    image = image.convert("RGB")
    scale = size / min(image.size)
    image = image.resize((round(image.width * scale), round(image.height * scale)), Image.BILINEAR)
    left, top = (image.width - size) // 2, (image.height - size) // 2
    image = image.crop((left, top, left + size, top + size))
    x = (np.asarray(image, dtype=np.float32) / 255 - MANIFEST["mean"]) / MANIFEST["std"]
    return x.transpose(2, 0, 1)[None].astype(np.float32)


@app.post("/predict")
async def predict(file: UploadFile = File(...), authorization: str = Header(default="")) -> dict:
    if authorization != f"Bearer {os.environ['API_KEY']}":
        raise HTTPException(status_code=401, detail="Invalid API key")
    try:
        image = Image.open(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(status_code=422, detail="Not a readable image")
    logits = SESSION.run(None, {"image": preprocess(image)})[0][0]
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return {"label": MANIFEST["classes"][int(p.argmax())], "confidence": float(p.max())}

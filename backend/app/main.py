"""
DeepFER backend API.

Exposes a small REST API used by the DeepFER frontend (and any other client)
to run facial emotion recognition on an uploaded image or a webcam snapshot.

Run locally with:
    uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import base64
import io
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .emotion_detector import get_detector, EMOTION_LABELS

app = FastAPI(
    title="DeepFER API",
    description="Facial Emotion Recognition using Deep Learning (CNN) - REST API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Base64Image(BaseModel):
    image: str  # data URL or raw base64 string


def _decode_to_bgr(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image. Please upload a valid image file.")
    return img


def _strip_data_url(b64_string: str) -> bytes:
    if "," in b64_string and b64_string.strip().startswith("data:"):
        b64_string = b64_string.split(",", 1)[1]
    try:
        return base64.b64decode(b64_string)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image payload.")


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "DeepFER", "emotion_classes": list(EMOTION_LABELS.values())}


@app.post("/api/predict")
async def predict_upload(file: UploadFile = File(...)):
    """Predict emotions from a multipart image upload (webcam snapshot or file)."""
    start = time.time()
    raw = await file.read()
    img = _decode_to_bgr(raw)

    detector = get_detector()
    faces = detector.detect(img)

    return {
        "faces_detected": len(faces),
        "results": faces,
        "processing_time_ms": round((time.time() - start) * 1000, 1),
    }


@app.post("/api/predict-base64")
def predict_base64(payload: Base64Image):
    """Predict emotions from a base64-encoded image (useful for JS canvas captures)."""
    start = time.time()
    raw = _strip_data_url(payload.image)
    img = _decode_to_bgr(raw)

    detector = get_detector()
    faces = detector.detect(img)

    return {
        "faces_detected": len(faces),
        "results": faces,
        "processing_time_ms": round((time.time() - start) * 1000, 1),
    }


# Serve the frontend (so the whole app can run from a single process/port too)
try:
    app.mount("/", StaticFiles(directory="../frontend", html=True), name="frontend")
except Exception:
    pass

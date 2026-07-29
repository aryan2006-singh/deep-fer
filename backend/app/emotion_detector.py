"""
DeepFER emotion detection engine.

Pipeline:
  1. Detect faces in a BGR image using an OpenCV Haar Cascade classifier.
  2. Crop, square, pad and resize each face to 64x64 grayscale.
  3. Normalize pixels to [-1, 1] and run them through a quantized TFLite
     Convolutional Neural Network (mini-Xception style, trained on FER2013)
     to obtain a probability distribution over 7 emotion classes.

Only three lightweight dependencies are required at runtime: opencv-python,
numpy and tflite-runtime (no full TensorFlow install needed).
"""
from __future__ import annotations

import os
from typing import List, Dict, Any

import cv2
import numpy as np

try:
    # Preferred: lightweight standalone interpreter package
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # pragma: no cover - fallback if only full TF is installed
    from tensorflow.lite import Interpreter

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
TFLITE_MODEL_PATH = os.path.join(MODELS_DIR, "emotion_model_quantized.tflite")
CASCADE_PATH = os.path.join(MODELS_DIR, "haarcascade_frontalface_default.xml")

EMOTION_LABELS = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral",
}

PADDING = 40           # border padding added around the whole image before cropping
FACE_OFFSET = (10, 10)  # extra margin (x, y) added around each detected face
TARGET_SIZE = (64, 64)  # CNN input resolution


class EmotionDetector:
    """Loads the face detector + CNN once and serves predictions."""

    def __init__(
        self,
        cascade_path: str = CASCADE_PATH,
        model_path: str = TFLITE_MODEL_PATH,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_face_size: int = 50,
    ):
        if not os.path.exists(cascade_path):
            raise FileNotFoundError(f"Haar cascade not found at {cascade_path}")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"TFLite model not found at {model_path}")

        self.face_detector = cv2.CascadeClassifier(cascade_path)
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_face_size = min_face_size

        self.interpreter = Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    # ---------- internal helpers -------------------------------------------------
    @staticmethod
    def _pad(gray_image: np.ndarray) -> np.ndarray:
        row, col = gray_image.shape[:2]
        bottom_strip = gray_image[row - 2 : row, 0:col]
        mean_value = cv2.mean(bottom_strip)[0]
        return cv2.copyMakeBorder(
            gray_image,
            PADDING, PADDING, PADDING, PADDING,
            borderType=cv2.BORDER_CONSTANT,
            value=[mean_value, mean_value, mean_value],
        )

    @staticmethod
    def _to_square(bbox):
        x, y, w, h = bbox
        if h > w:
            diff = h - w
            x -= diff // 2
            w += diff
        elif w > h:
            diff = w - h
            y -= diff // 2
            h += diff
        return x, y, w, h

    @staticmethod
    def _apply_offsets(face_coords):
        x, y, w, h = face_coords
        x_off, y_off = FACE_OFFSET
        return x - x_off, x + w + x_off, y - y_off, y + h + y_off

    def _find_faces(self, gray_image: np.ndarray):
        return self.face_detector.detectMultiScale(
            gray_image,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            flags=cv2.CASCADE_SCALE_IMAGE,
            minSize=(self.min_face_size, self.min_face_size),
        )

    def _classify(self, gray_face: np.ndarray) -> Dict[str, float]:
        face = gray_face.astype("float32") / 255.0
        face = (face - 0.5) * 2.0
        face = np.expand_dims(face, axis=(0, -1))  # -> (1, 64, 64, 1)

        self.interpreter.set_tensor(self.input_details[0]["index"], face)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details[0]["index"])[0]

        return {EMOTION_LABELS[i]: round(float(score), 4) for i, score in enumerate(output)}

    # ---------- public API ---------------------------------------------------
    def detect(self, bgr_image: np.ndarray) -> List[Dict[str, Any]]:
        """Detect faces + emotions in a BGR (OpenCV-style) image array."""
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        faces = self._find_faces(gray)
        padded_gray = self._pad(gray)

        results = []
        for (x, y, w, h) in faces:
            x, y, w, h = self._to_square((x, y, w, h))
            x1, x2, y1, y2 = self._apply_offsets((x, y, w, h))

            # shift into padded coordinate space
            x1, x2, y1, y2 = x1 + PADDING, x2 + PADDING, y1 + PADDING, y2 + PADDING
            x1, y1 = max(0, x1), max(0, y1)

            face_crop = padded_gray[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue
            try:
                face_resized = cv2.resize(face_crop, TARGET_SIZE)
            except cv2.error:
                continue

            emotions = self._classify(face_resized)
            dominant = max(emotions, key=emotions.get)

            results.append(
                {
                    "box": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)},
                    "emotions": emotions,
                    "dominant_emotion": dominant,
                    "confidence": emotions[dominant],
                }
            )

        return results


_detector_singleton: EmotionDetector | None = None


def get_detector() -> EmotionDetector:
    """Lazily instantiate a single shared EmotionDetector (models loaded once)."""
    global _detector_singleton
    if _detector_singleton is None:
        _detector_singleton = EmotionDetector()
    return _detector_singleton

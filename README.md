# DeepFER — Facial Emotion Recognition Using Deep Learning

A full-stack web application that detects faces in an image or webcam feed and
classifies the emotion being expressed using a Convolutional Neural Network (CNN).

Matches the 7 emotion classes from the project brief: **angry, disgust, fear,
happy, sad, surprise, neutral.**

## Architecture

```
DeepFER/
├── backend/                  Python REST API (FastAPI)
│   ├── app/
│   │   ├── main.py           API routes: /api/health, /api/predict, /api/predict-base64
│   │   ├── emotion_detector.py   Face detection + CNN inference pipeline
│   │   └── models/
│   │       ├── haarcascade_frontalface_default.xml   OpenCV face detector
│   │       └── emotion_model_quantized.tflite         Quantized CNN (7-class emotion classifier)
│   ├── requirements.txt
│   └── run.sh                 One-command launcher
├── frontend/                  Static web client (no build step required)
│   ├── index.html
│   ├── style.css
│   └── script.js              Webcam capture, image upload, results UI
└── README.md
```

**Pipeline:** an image (webcam snapshot or upload) → OpenCV Haar Cascade
detects the face bounding box → the face is cropped, squared, padded and
resized to 64x64 grayscale → normalized pixels are fed into a CNN
(mini-Xception style architecture, trained on FER-style facial expression
data) running via TensorFlow Lite → the model outputs a probability for each
of the 7 emotion classes → the API returns bounding boxes + per-class scores
+ the dominant emotion.

This directly implements the objectives from the project brief: data
preprocessing (face crop/normalize), a CNN-based model, real-time inference,
and a user-friendly application interface.

## Running it locally

Requirements: Python 3.9+.

```bash
cd backend
bash run.sh
```

This creates a virtual environment, installs dependencies, and starts the
API + frontend together at **https://deep-fer.onrender.com**. Open that URL in a
browser — the frontend is served directly by the backend.

To run the frontend separately (e.g. for a plain static file server), just
start the backend on port 8000 and open `frontend/index.html` in a browser;
`script.js` auto-detects the API origin, falling back to
`https://deep-fer.onrender.com` when opened as a local file.

## API reference

| Endpoint | Method | Body | Description |
|---|---|---|---|
| `/api/health` | GET | – | Service status + list of emotion classes |
| `/api/predict` | POST | `multipart/form-data`, field `file` | Predict from an uploaded image file |
| `/api/predict-base64` | POST | `{"image": "data:image/jpeg;base64,..."}` | Predict from a base64/data-URL image (used by the webcam capture) |

Example response:

```json
{
  "faces_detected": 1,
  "results": [
    {
      "box": { "x": 177, "y": 66, "width": 94, "height": 94 },
      "emotions": {
        "angry": 0.0, "disgust": 0.0, "fear": 0.0,
        "happy": 0.9963, "sad": 0.0, "surprise": 0.0034, "neutral": 0.0002
      },
      "dominant_emotion": "happy",
      "confidence": 0.9963
    }
  ],
  "processing_time_ms": 78.9
}
```

## Frontend features

- **Webcam tab** — live camera preview, one-click capture, bounding box +
  label drawn over the detected face.
- **Upload tab** — drag-and-drop or click-to-browse image upload.
- Dominant emotion shown with an emoji + confidence, plus a full breakdown
  bar chart across all 7 classes.
- Live API connection indicator in the header.

## Notes on the model

The bundled `.tflite` model is a compact CNN (~90 KB, quantized) trained on
FER-style facial expression data — the same 7-class taxonomy described in
the project brief. Using a quantized model keeps inference fast enough for
real-time / webcam use without requiring a GPU or a full TensorFlow install
(only `ai-edge-litert`, a lightweight interpreter, is needed at runtime).

To swap in your own fine-tuned model: drop a replacement `.tflite` file into
`backend/app/models/`, keep the same 64x64 grayscale input / 7-class softmax
output contract, and update `emotion_detector.py`'s `EMOTION_LABELS` if your
class order differs.

## Next steps for production

- Add authentication / rate limiting if exposed publicly.
- Containerize (Dockerfile) for consistent deployment.
- Add automated tests (pytest) around `EmotionDetector.detect`.
- Optionally swap the Haar Cascade for a DNN-based face detector for higher
  accuracy on non-frontal faces.

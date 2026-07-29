// DeepFER frontend logic: webcam capture, image upload, calls to the FastAPI backend.

const API_BASE = (location.protocol === "http:" || location.protocol === "https:")
  ? location.origin
  : "http://localhost:8000";

const EMOJI = {
  angry: "😠", disgust: "🤢", fear: "😨",
  happy: "😄", sad: "😢", surprise: "😲", neutral: "😐",
};
const ORDER = ["happy", "neutral", "surprise", "sad", "angry", "fear", "disgust"];

// ---------- tabs ----------
const tabs = document.querySelectorAll(".tab");
const webcamTab = document.getElementById("webcamTab");
const uploadTab = document.getElementById("uploadTab");
tabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    tabs.forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    const isWebcam = tab.dataset.tab === "webcam";
    webcamTab.classList.toggle("hidden", !isWebcam);
    uploadTab.classList.toggle("hidden", isWebcam);
  });
});

// ---------- health check ----------
async function checkHealth() {
  const dot = document.getElementById("statusDot");
  const text = document.getElementById("statusText");
  try {
    const res = await fetch(`${API_BASE}/api/health`);
    if (!res.ok) throw new Error("bad status");
    await res.json();
    dot.classList.add("ok");
    text.textContent = "API connected";
  } catch (e) {
    dot.classList.remove("ok");
    text.textContent = "API offline — start the backend";
  }
}
checkHealth();
setInterval(checkHealth, 8000);

// ---------- webcam ----------
const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const startCamBtn = document.getElementById("startCam");
const captureBtn = document.getElementById("captureBtn");
let stream = null;

startCamBtn.addEventListener("click", async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    video.srcObject = stream;
    captureBtn.disabled = false;
    startCamBtn.textContent = "Restart Camera";
  } catch (e) {
    alert("Could not access the webcam: " + e.message);
  }
});

captureBtn.addEventListener("click", async () => {
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  const dataUrl = canvas.toDataURL("image/jpeg", 0.92);
  await analyzeBase64(dataUrl);
  drawOverlayFromLastResult(video.videoWidth, video.videoHeight);
});

function drawOverlayFromLastResult(vw, vh) {
  overlay.width = video.clientWidth;
  overlay.height = video.clientHeight;
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (!window.__lastResults || !window.__lastResults.length) return;
  const scaleX = overlay.width / vw;
  const scaleY = overlay.height / vh;
  ctx.strokeStyle = "#7c5cff";
  ctx.lineWidth = 3;
  ctx.font = "14px Segoe UI";
  ctx.fillStyle = "#7c5cff";
  window.__lastResults.forEach((f) => {
    const { x, y, width, height } = f.box;
    ctx.strokeRect(x * scaleX, y * scaleY, width * scaleX, height * scaleY);
    ctx.fillText(`${f.dominant_emotion} ${(f.confidence * 100).toFixed(0)}%`, x * scaleX, y * scaleY - 6);
  });
}

// ---------- upload ----------
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const previewImg = document.getElementById("previewImg");
const analyzeUploadBtn = document.getElementById("analyzeUploadBtn");
let selectedFile = null;

dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("drag"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag");
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) handleFile(fileInput.files[0]);
});

function handleFile(file) {
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    previewImg.classList.remove("hidden");
    document.getElementById("dropzoneText").textContent = file.name;
  };
  reader.readAsDataURL(file);
  analyzeUploadBtn.disabled = false;
}

analyzeUploadBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  const form = new FormData();
  form.append("file", selectedFile);
  await analyzeMultipart(form);
});

// ---------- API calls ----------
async function analyzeBase64(dataUrl) {
  setLoading(true);
  try {
    const res = await fetch(`${API_BASE}/api/predict-base64`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl }),
    });
    const data = await res.json();
    renderResults(data);
  } catch (e) {
    alert("Prediction failed: " + e.message);
  } finally {
    setLoading(false);
  }
}

async function analyzeMultipart(formData) {
  setLoading(true);
  try {
    const res = await fetch(`${API_BASE}/api/predict`, { method: "POST", body: formData });
    const data = await res.json();
    renderResults(data);
  } catch (e) {
    alert("Prediction failed: " + e.message);
  } finally {
    setLoading(false);
  }
}

function setLoading(isLoading) {
  [captureBtn, analyzeUploadBtn].forEach((b) => (b.disabled = isLoading || b.disabled));
}

function renderResults(data) {
  window.__lastResults = data.results || [];
  const emptyState = document.getElementById("emptyState");
  const resultBlock = document.getElementById("resultBlock");

  if (!data.faces_detected) {
    emptyState.textContent = "No face detected — try better lighting or a closer shot.";
    emptyState.classList.remove("hidden");
    resultBlock.classList.add("hidden");
    return;
  }

  emptyState.classList.add("hidden");
  resultBlock.classList.remove("hidden");

  const top = data.results[0];
  document.getElementById("dominantEmoji").textContent = EMOJI[top.dominant_emotion] || "🙂";
  document.getElementById("dominantLabel").textContent = top.dominant_emotion;
  document.getElementById("dominantScore").textContent = `${(top.confidence * 100).toFixed(1)}% confidence`;

  const bars = document.getElementById("bars");
  bars.innerHTML = "";
  ORDER.forEach((label) => {
    const score = top.emotions[label] ?? 0;
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <span class="cap">${label}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${(score * 100).toFixed(1)}%"></div></div>
      <span class="pct">${(score * 100).toFixed(0)}%</span>
    `;
    bars.appendChild(row);
  });

  document.getElementById("facesDetected").textContent = `${data.faces_detected} face(s) detected`;
  document.getElementById("latency").textContent = `${data.processing_time_ms} ms`;
}

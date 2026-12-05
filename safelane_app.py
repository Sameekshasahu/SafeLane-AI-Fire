import base64
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

try:
    import winsound
except ImportError:
    winsound = None

REPO_DIR = Path(__file__).resolve().parent
MODEL_PATH = REPO_DIR / "model" / "best.pt"
SAMPLE_IMAGE_PATH = REPO_DIR / "results" / "best_frame.jpg"
EVENT_FOLDER = REPO_DIR / "events"
EVENT_FOLDER.mkdir(parents=True, exist_ok=True)

# Notebook configuration defaults
CONFIDENCE_THRESHOLD = 0.10
PREDICT_CONF = 0.25
FRAME_SKIP = 2
FRAME_WIDTH = 640
CONFIRMATION_TIME = 1.0
EVENT_END_TIME = 10.0
BEEP_FREQUENCY = 2000
BEEP_DURATION = 1000

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model weights not found at {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

app = FastAPI(title="SafeLane-AI Fire Detection")
app.mount("/events", StaticFiles(directory=str(EVENT_FOLDER)), name="events")


class IncidentState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = False
        self.source = 0
        self.alarm_enabled = True
        self.frame_id = 0
        self.fire_start_time: float | None = None
        self.last_fire_time: float | None = None
        self.event_active = False
        self.alarm_played = False
        self.incident_id: str | None = None
        self.incident_folder: Path | None = None
        self.best_confidence = 0.0
        self.best_frame: np.ndarray | None = None
        self.confidence = 0.0
        self.fps = 0.0
        self.elapsed = 0.0
        self.camera_error: str | None = None
        self.confidence_history: deque[float] = deque(maxlen=150)
        self.logs: list[dict] = []

    def reset_event(self) -> None:
        self.fire_start_time = None
        self.last_fire_time = None
        self.event_active = False
        self.alarm_played = False
        self.incident_id = None
        self.incident_folder = None
        self.best_confidence = 0.0
        self.best_frame = None
        self.elapsed = 0.0


state = IncidentState()


def play_alarm_async() -> None:
    if winsound is None or not state.alarm_enabled:
        return

    def _beep() -> None:
        try:
            winsound.Beep(BEEP_FREQUENCY, BEEP_DURATION)
        except Exception:
            pass

    threading.Thread(target=_beep, daemon=True).start()


def process_frame(frame: np.ndarray, previous_time: float) -> tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    new_height = max(1, int(h * FRAME_WIDTH / w))
    resized = cv2.resize(frame, (FRAME_WIDTH, new_height))

    results = model.predict(source=resized, conf=PREDICT_CONF, verbose=False)
    result = results[0]
    annotated = result.plot()

    confidence = float(result.boxes.conf.max()) if len(result.boxes) else 0.0
    now = time.time()
    fps = 1.0 / max(now - previous_time, 1e-6)

    with state.lock:
        state.confidence = confidence
        state.fps = fps
        state.confidence_history.append(confidence)

        if confidence > state.best_confidence:
            state.best_confidence = confidence
            state.best_frame = annotated.copy()

        if confidence >= CONFIDENCE_THRESHOLD:
            if state.fire_start_time is None:
                state.fire_start_time = now
            state.last_fire_time = now
            state.elapsed = now - state.fire_start_time

            if state.elapsed >= CONFIRMATION_TIME and not state.event_active:
                state.event_active = True
                state.incident_id = "INCIDENT_" + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                state.incident_folder = EVENT_FOLDER / state.incident_id
                state.incident_folder.mkdir(parents=True, exist_ok=True)
                if state.best_frame is not None:
                    cv2.imwrite(str(state.incident_folder / "best_frame.jpg"), state.best_frame)
                state.logs.insert(
                    0,
                    {
                        "id": state.incident_id,
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "confidence": round(confidence, 3),
                        "image": f"/events/{state.incident_id}/best_frame.jpg",
                    },
                )
                if not state.alarm_played:
                    state.alarm_played = True
                    play_alarm_async()
        else:
            state.fire_start_time = None
            state.elapsed = 0.0
            if state.event_active and state.last_fire_time is not None:
                if now - state.last_fire_time >= EVENT_END_TIME:
                    if state.best_frame is not None and state.incident_folder is not None:
                        cv2.imwrite(str(state.incident_folder / "best_frame.jpg"), state.best_frame)
                    state.reset_event()

        elapsed_display = state.elapsed
        active_display = state.event_active

    cv2.putText(annotated, f"FPS : {fps:.1f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(
        annotated, f"Confidence : {confidence:.2f}", (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
    )
    cv2.putText(
        annotated, f"Fire Timer : {elapsed_display:.1f}s", (15, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
    )
    status = "EVENT ACTIVE" if active_display else "NORMAL"
    color = (0, 0, 255) if active_display else (0, 255, 0)
    cv2.putText(annotated, status, (15, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    return annotated, now


def camera_stream_generator():
    cap = cv2.VideoCapture(state.source)
    if not cap.isOpened():
        with state.lock:
            state.camera_error = (
                f"Cannot open camera source {state.source}. "
                "Connect a webcam / OBS Virtual Camera or upload an image below."
            )
            state.running = False
        return

    with state.lock:
        state.camera_error = None
        state.running = True

    previous_time = time.time()
    frame_id = 0
    last_annotated = None
    try:
        while True:
            with state.lock:
                if not state.running:
                    break
            ret, frame = cap.read()
            if not ret:
                break
            frame_id += 1
            if frame_id % FRAME_SKIP != 0 and last_annotated is not None:
                out = frame
            else:
                out, previous_time = process_frame(frame, previous_time)
                last_annotated = out

            ok, buffer = cv2.imencode(".jpg", out)
            if not ok:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
    finally:
        cap.release()
        with state.lock:
            state.running = False


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SafeLane-AI | Real-Time Fire Detection</title>
  <style>
    :root { --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#f3f4f6; --muted:#9ca3af; --ok:#22c55e; --danger:#ef4444; --accent:#f97316; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
    body { margin:0; background:var(--bg); color:var(--text); padding:24px; }
    .container { max-width:1160px; margin:0 auto; }
    header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:20px; }
    h1 { margin:0; font-size:1.6rem; }
    .subtitle { color:var(--muted); font-size:0.9rem; margin-top:4px; }
    .badge { padding:6px 14px; border-radius:999px; font-weight:700; font-size:0.85rem; }
    .badge.ok { background:rgba(34,197,94,0.15); color:var(--ok); border:1px solid rgba(34,197,94,0.4); }
    .badge.danger { background:rgba(239,68,68,0.2); color:var(--danger); border:1px solid rgba(239,68,68,0.5); }
    .grid { display:grid; grid-template-columns: 2fr 1fr; gap:20px; }
    @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
    .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
    .controls { display:flex; flex-wrap:wrap; gap:10px; margin-bottom:14px; align-items:center; }
    button { background:var(--accent); color:#fff; border:none; padding:9px 14px; border-radius:8px; cursor:pointer; font-weight:600; }
    button.secondary { background:#374151; }
    button:hover { opacity:0.92; }
    .metrics { display:grid; grid-template-columns: repeat(3, 1fr); gap:10px; margin-bottom:14px; }
    .metric { background:#0f172a; border:1px solid var(--border); border-radius:8px; padding:10px; }
    .metric-label { font-size:0.75rem; color:var(--muted); }
    .metric-value { font-size:1.25rem; font-weight:700; margin-top:2px; }
    .viewer { width:100%; min-height:360px; background:#030712; border-radius:10px; border:1px solid var(--border); display:flex; align-items:center; justify-content:center; overflow:hidden; position:relative; }
    .viewer img { max-width:100%; max-height:480px; display:block; }
    .placeholder { color:var(--muted); text-align:center; padding:24px; }
    .upload-box { margin-top:14px; display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
    input[type=file] { color:var(--muted); }
    .log-item { border-bottom:1px solid var(--border); padding:10px 0; display:flex; justify-content:space-between; align-items:center; gap:10px; }
    .log-item:last-child { border-bottom:none; }
    .log-thumb { width:64px; height:48px; object-fit:cover; border-radius:6px; border:1px solid var(--border); }
    .err { color:#fca5a5; background:rgba(239,68,68,0.12); border:1px solid rgba(239,68,68,0.3); padding:10px; border-radius:8px; margin-top:10px; display:none; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>SafeLane-AI &mdash; Fire Detection &amp; Incident Manager</h1>
        <div class="subtitle">YOLO11s model loaded from <code>model/best.pt</code></div>
      </div>
      <span id="statusBadge" class="badge ok">NORMAL</span>
    </header>

    <div class="grid">
      <div class="card">
        <div class="controls">
          <button onclick="startCamera()">Start Live Camera (Index 0)</button>
          <button class="secondary" onclick="stopCamera()">Stop Camera</button>
          <button class="secondary" onclick="runSample()">Test Sample Image</button>
          <label style="margin-left:auto; font-size:0.85rem; color:var(--muted);">
            <input type="checkbox" id="alarmToggle" checked onchange="toggleAlarm()" /> Alarm Beep
          </label>
        </div>

        <div class="metrics">
          <div class="metric"><div class="metric-label">Confidence</div><div id="mConf" class="metric-value">0.00</div></div>
          <div class="metric"><div class="metric-label">Fire Timer</div><div id="mTimer" class="metric-value">0.0s</div></div>
          <div class="metric"><div class="metric-label">FPS</div><div id="mFps" class="metric-value">0.0</div></div>
        </div>

        <div class="viewer" id="viewer">
          <div class="placeholder">Click <b>Start Live Camera</b>, <b>Test Sample Image</b>, or upload an image below.</div>
        </div>
        <div id="errBox" class="err"></div>

        <div class="upload-box">
          <input type="file" id="imageInput" accept="image/*" />
          <button class="secondary" onclick="analyzeUpload()">Detect Fire in Image</button>
        </div>
      </div>

      <div class="card">
        <h3 style="margin-top:0;">Incident Log</h3>
        <div id="logs" style="color:var(--muted); font-size:0.9rem;">No confirmed incidents yet.</div>
      </div>
    </div>
  </div>

  <script>
    function showImage(src) {
      document.getElementById('viewer').innerHTML = `<img src="${src}" alt="Detection output" />`;
    }
    function startCamera() {
      document.getElementById('errBox').style.display = 'none';
      fetch('/camera/start', { method: 'POST' }).then(() => {
        showImage('/video_feed?t=' + Date.now());
      });
    }
    function stopCamera() {
      fetch('/camera/stop', { method: 'POST' });
      document.getElementById('viewer').innerHTML = '<div class="placeholder">Camera stopped.</div>';
    }
    async function runSample() {
      document.getElementById('errBox').style.display = 'none';
      const res = await fetch('/analyze_sample', { method: 'POST' });
      const data = await res.json();
      if (!res.ok) { showErr(data.detail || 'Error'); return; }
      showImage('data:image/jpeg;base64,' + data.image_b64);
      updateMetrics(data);
    }
    async function analyzeUpload() {
      const inp = document.getElementById('imageInput');
      if (!inp.files.length) return;
      const fd = new FormData();
      fd.append('file', inp.files[0]);
      const res = await fetch('/analyze_image', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) { showErr(data.detail || 'Error'); return; }
      showImage('data:image/jpeg;base64,' + data.image_b64);
      updateMetrics(data);
    }
    function toggleAlarm() {
      const enabled = document.getElementById('alarmToggle').checked;
      fetch('/alarm?enabled=' + enabled, { method: 'POST' });
    }
    function showErr(msg) {
      const b = document.getElementById('errBox');
      b.textContent = msg;
      b.style.display = 'block';
    }
    function updateMetrics(d) {
      document.getElementById('mConf').textContent = (d.confidence ?? 0).toFixed(2);
      document.getElementById('mTimer').textContent = (d.elapsed ?? 0).toFixed(1) + 's';
      document.getElementById('mFps').textContent = (d.fps ?? 0).toFixed(1);
    }
    setInterval(async () => {
      try {
        const res = await fetch('/status');
        const s = await res.json();
        updateMetrics(s);
        const badge = document.getElementById('statusBadge');
        if (s.event_active) {
          badge.textContent = 'EVENT ACTIVE';
          badge.className = 'badge danger';
        } else {
          badge.textContent = 'NORMAL';
          badge.className = 'badge ok';
        }
        if (s.camera_error) showErr(s.camera_error);
        const logsEl = document.getElementById('logs');
        if (s.logs && s.logs.length) {
          logsEl.innerHTML = s.logs.map(l => `
            <div class="log-item">
              <div>
                <div style="font-weight:600;color:#f3f4f6;">${l.id}</div>
                <div style="font-size:0.8rem;">${l.time} &bull; conf ${l.confidence}</div>
              </div>
              <img class="log-thumb" src="${l.image}" />
            </div>
          `).join('');
        }
      } catch (e) {}
    }, 1000);
  </script>
</body>
</html>"""


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_path": str(MODEL_PATH),
        "classes": model.names,
    }


@app.get("/status")
def status() -> dict:
    with state.lock:
        return {
            "running": state.running,
            "event_active": state.event_active,
            "confidence": state.confidence,
            "elapsed": state.elapsed,
            "fps": state.fps,
            "camera_error": state.camera_error,
            "logs": state.logs[:20],
        }


@app.post("/camera/start")
def start_camera() -> dict:
    with state.lock:
        state.camera_error = None
        state.running = True
    return {"running": True}


@app.post("/camera/stop")
def stop_camera() -> dict:
    with state.lock:
        state.running = False
    return {"running": False}


@app.post("/alarm")
def set_alarm(enabled: bool = True) -> dict:
    with state.lock:
        state.alarm_enabled = enabled
    return {"alarm_enabled": state.alarm_enabled}


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        camera_stream_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


def _encode_image_response(frame: np.ndarray) -> dict:
    prev = time.time() - 0.03
    annotated, _ = process_frame(frame, prev)
    ok, buf = cv2.imencode(".jpg", annotated)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode output image")
    with state.lock:
        conf = state.confidence
        elapsed = state.elapsed
        fps = state.fps
    return {
        "image_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
        "confidence": conf,
        "elapsed": elapsed,
        "fps": fps,
        "classes": model.names,
    }


@app.post("/analyze_sample")
def analyze_sample() -> JSONResponse:
    if not SAMPLE_IMAGE_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample image not found")
    frame = cv2.imread(str(SAMPLE_IMAGE_PATH))
    if frame is None:
        raise HTTPException(status_code=500, detail="Could not read sample image")
    return JSONResponse(_encode_image_response(frame))


@app.post("/analyze_image")
async def analyze_image(file: UploadFile = File(...)) -> JSONResponse:
    data = await file.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
    return JSONResponse(_encode_image_response(frame))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)

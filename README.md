# AI Traffic Violation Detection (SmartTraffic AI)

An AI-powered traffic violation detection web application built with **FastAPI**, **Ultralytics YOLO**, and **React**. It detects two types of traffic violations from uploaded images and videos:

- **No-Helmet Violation:** Detected on both images and videos using a YOLO helmet model (`best3.pt`) with temporal score smoothing across tracked frames to reduce false positives.
- **Red-Light Violation:** Detected on videos using a YOLO vehicle model (`best_v6.pt`), ByteTrack object tracking, a user-drawn virtual stop line on the first frame, and a timer-based traffic signal simulation.

---

## Features

- **Image Analysis:** Upload a traffic photo (`JPEG`/`PNG`) to receive an annotated image with bounding boxes and a list of helmet/no-helmet detections.
- **Video Analysis with Live Streaming:** Upload a video (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`), draw a stop line on the first frame, and stream real-time detection batches (`frame_batch`) over WebSocket while watching playback.
- **Multi-Object Tracking & Deduplication:** Uses ByteTrack (`bytetrack.yaml`) with accumulated violation scoring for helmet checks and IoU / center-distance / time-window deduplication (`ViolationDeduper`) to prevent duplicate alerts when tracker IDs flicker.
- **Vehicle Counting & Statistics:** Tracks violation counts by category (`No Helmet`, `Total Violations`, and vehicle types such as `car`, `bus`, `truck`, `motorcycle`, `bicycle`).
- **CSV Export:** View timestamped violation records synchronized with video playback and export them as `traffic_violations.csv` (UTF-8 with BOM for Excel compatibility).

---

## Architecture

```text
┌──────────────────────────┐   HTTP / WebSocket   ┌────────────────────────────┐
│  React Frontend (web/)   │ ───────────────────▶ │  FastAPI Backend (backend/)│
│  - Image & video upload  │                      │  - REST + WS streaming     │
│  - Stop-line drawing UI  │ ◀─────────────────── │  - ByteTrack & dedupe      │
│  - Live overlay & CSV    │  frame_batch, stats  │  - Signal timer simulation │
└──────────────────────────┘                      └─────────────┬──────────────┘
                                                                │
                                                  ┌─────────────▼──────────────┐
                                                  │  YOLO Models (ai_modules/) │
                                                  │  - best3.pt   (helmet)     │
                                                  │  - best_v6.pt (vehicle)    │
                                                  └────────────────────────────┘
```

---

## Project Structure

```text
.
├── ai_modules/
│   ├── helmet_detect/
│   │   ├── training/             # Training notebook & data.yaml.example
│   │   └── weights/best3.pt      # Pretrained helmet detection weights (Git LFS)
│   └── vehicle_detect/
│       ├── training/             # Training notebook & data.yaml.example
│       └── weights/best_v6.pt    # Pretrained vehicle detection weights (Git LFS)
├── backend/
│   ├── main.py                   # FastAPI app, REST & WebSocket endpoints, inference loop
│   ├── config.py                 # Environment-configurable settings
│   ├── red_light_service.py      # Vehicle tracking & red-light crossing service
│   ├── red_light_utils.py        # Line-crossing geometry & traffic signal simulation
│   ├── dedupe_utils.py           # Spatial & temporal violation deduplication
│   ├── requirements.txt          # Python dependencies
│   └── temp_videos/              # Temporary upload folder (auto-cleaned after processing)
├── web/
│   ├── public/                   # Static assets
│   ├── src/
│   │   ├── components/           # DetectionViewer, LineDrawerOverlay, UploadSection, ViolationPanel
│   │   ├── hooks/                # useVideoDetectionBackend, useDetectionLogs
│   │   ├── config.js             # Backend API & WebSocket base URLs
│   │   └── App.js                # Main React application
│   ├── package.json
│   └── package-lock.json
├── .gitattributes                # Git LFS tracking for *.pt and *.zip
└── THIET_KE_HE_THONG.md          # Original system design document
```

---

## Prerequisites

- **Python** `3.9+` (tested on Python `3.13`)
- **Node.js** `18+` and **npm**
- **Git LFS** (required to download the pretrained `.pt` model files when cloning)
- *(Optional)* NVIDIA GPU with CUDA for faster inference; runs on CPU by default if CUDA PyTorch is not installed.

---

## Setup & Running Locally

### 1. Clone the Repository (with Git LFS)

```bash
git lfs install
git clone https://github.com/sathya200654/traffic.git
cd traffic
git lfs pull
```

Verify that both `ai_modules/helmet_detect/weights/best3.pt` and `ai_modules/vehicle_detect/weights/best_v6.pt` are ~21.5 MB each (not 133-byte LFS pointer files).

### 2. Start the Backend (`backend/`)

> **Important:** Run `uvicorn` from inside the `backend/` folder because `main.py` imports sibling modules (`config`, `red_light_service`, `dedupe_utils`) directly.

**Windows (PowerShell):**

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install lap
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

**macOS / Linux:**

```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install lap
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Verify the backend at `http://localhost:8000` (health check) or `http://localhost:8000/docs` (Swagger UI).

### 3. Start the Frontend (`web/`)

Open a second terminal:

```bash
cd web
npm ci
npm start
```

*(If `npm install` hits a peer dependency conflict with React 19 and `react-scripts`, use `npm ci` or `npm install --legacy-peer-deps`.)*

Open `http://localhost:3000` in your browser.

If the backend runs on a different host or port, create `web/.env`:

```env
REACT_APP_API_BASE_URL=http://<host>:8000
REACT_APP_WS_BASE_URL=ws://<host>:8000
```

---

## How to Use

1. Open `http://localhost:3000` and verify the header badge reads **System Active**.
2. **Image Detection (Helmet Check):**
   - Click or drag-and-drop an image onto **Upload image / video for analysis**.
   - View the annotated bounding boxes in **Detection Viewer** and detected entries in **Violation Records**.
3. **Video Detection (Red-Light + Helmet Check):**
   - Upload a traffic video (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`).
   - On the first frame overlay:
     1. Click the **start point** on one side of the road/stop line.
     2. Click the **end point** on the opposite side to draw the virtual stop line.
     3. Click **Confirm & Run**.
   - Watch real-time bounding boxes, the simulated **SIGNAL** countdown (`green` / `red`), live violation counters, and timestamped entries in **Violation Records**.
4. Click **Download CSV** in the **Violation Records** header to save `traffic_violations.csv`.

---

## API Overview

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check |
| `POST` | `/api/detect` | Run helmet violation detection on an uploaded image (`multipart/form-data`, field `file`) |
| `POST` | `/api/upload_video` | Upload a video to `backend/temp_videos/` and return its generated filename |
| `GET` | `/api/video_first_frame/{filename}` | Return the first frame as a base64 JPEG for stop-line drawing |
| `WS` | `/api/ws/video/{filename}?line_coords=...` | Stream frame batches, progress updates, and final violation statistics |

---

## Configuration

All settings in `backend/config.py` can be overridden with environment variables. Common options:

| Variable | Default | Purpose |
|---|---|---|
| `HELMET_MODEL_PATH` | `ai_modules/helmet_detect/weights/best3.pt` | Path to helmet YOLO weights |
| `VEHICLE_MODEL_PATH` | `ai_modules/vehicle_detect/weights/best_v6.pt` | Path to vehicle YOLO weights |
| `FRAME_SKIP` | `2` | Process 1 out of every `N` frames (higher = faster on CPU) |
| `HELMET_VIOLATION_SCORE_THRESHOLD` | `10` | Accumulated score needed to confirm a no-helmet violation |
| `VIOLATION_DEDUPE_TIME_WINDOW_SEC` | `1.5` | Time window (seconds) for suppressing duplicate alerts |
| `TRAFFIC_LIGHT_GREEN_DURATION_SEC` | `10` | Simulated green phase duration (seconds) |
| `TRAFFIC_LIGHT_RED_DURATION_SEC` | `10` | Simulated red phase duration (seconds) |
| `MAX_VIDEO_UPLOAD_BYTES` | `524288000` (500 MB) | Maximum uploaded video size |
| `MODEL_EXECUTOR_MAX_WORKERS` | `2` | Thread pool worker count for YOLO inference |

Example in PowerShell:

```powershell
$env:FRAME_SKIP = "3"; uvicorn main:app --port 8000
```

---

## Known Limitations

- **Simulated Traffic Signal:** The traffic light alternates strictly on a timer (`10s` green, `10s` red by default) rather than reading actual traffic lights in the video footage.
- **No License Plate Recognition (ANPR):** Vehicles are tracked by ByteTrack IDs (`#1`, `#2`, etc.) without license plate OCR.
- **Session-Only Storage:** Violation logs are held in browser memory and exported to CSV; there is no backend database.
- **Live Browser Overlays:** For videos, bounding boxes and the stop line are rendered as live overlays in the React player rather than exporting a re-encoded `.mp4` file.

---

## Tech Stack

`FastAPI` · `Uvicorn` · `Ultralytics YOLO` · `ByteTrack` · `OpenCV` · `NumPy` · `React 19` · `WebSocket`

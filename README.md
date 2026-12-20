# ISL Connect AI

**Real-Time Indian Sign Language Detection Using Deep Learning**
*Breaking Communication Barriers Through Artificial Intelligence* · **Everyone deserves to be understood.**

ISL Connect AI watches your webcam, recognises five Indian Sign Language (ISL) signs
(**Hello, Happy, Loud, Good Morning, Thank You**), writes them as text and reads them aloud.
It is an *isolated-sign* prototype: it recognises one sign at a time and does **not** translate
full ISL sentences or grammar.

---

## 1. Problem and objectives

People who use ISL and people who do not understand it often cannot talk to each other easily.
This project builds an assistive tool that:

* recognises supported ISL signs from a webcam in real time;
* tracks hands, fingers, wrists and upper body with Google **MediaPipe**;
* understands *moving* (temporal) signs with an **LSTM** neural network;
* turns accepted signs into readable text and speech;
* teaches the signs with real reference videos;
* is measured honestly on held-out test videos.

## 2. Features

| Area | What you get |
|---|---|
| Camera | Browser camera (`getUserMedia` + native `<video>`), start/stop/restart, camera picker, permission and "camera busy" messages, 8-second first-frame timeout (no endless loading), works even when the backend is off. Optional OpenCV fallback camera. |
| Recognition | WebSocket stream (~12 frames/s, one frame in flight, newest-frame processing), per-session MediaPipe trackers and buffers, LSTM over 30 time-sampled frames, confidence + stability + hand-presence rules, duplicate prevention. |
| Overlay | Hand points, finger connections, wrist, upper-body pose and hand boxes drawn on the video; "Show Landmarks" toggle; mirroring is display-only. |
| Words | Large latest sign, editable text, Copy, Undo (multi-word signs removed as one), Clear, Save as .txt, history. |
| Speech | Speak Aloud, Replay, Stop, Auto Speak (only new words), Mute, speed, volume, voice picker, "Test speech", optional offline pyttsx3 voice. |
| Learn Signs | Real INCLUDE reference video per sign, replay, 6-frame picture strip, practice notes measured from the video's landmarks, "Practice This Sign". |
| Project Details | Every metric and chart read from the saved report files ("Not available" when missing), architecture diagram, downloadable reports. |
| Diagnostics | Collapsed panel: camera mode, socket state, frames sent/received/processed/dropped, FPS, hands, pose, buffer, top-3, confidence, threshold, stability, rejection reason, latency, latest error. |

## 3. Technology

React 19 · TypeScript · Vite 6 · Tailwind CSS 3 · Lucide · Recharts — Python 3.11 · FastAPI · Uvicorn · WebSocket · Pydantic — OpenCV · MediaPipe Tasks 0.10.21 — TensorFlow 2.18 / Keras 3.8 — scikit-learn · Pandas · Matplotlib · Seaborn — Browser Speech Synthesis · pyttsx3 (optional) — Pytest · Vitest.

Why these versions: MediaPipe 0.10.21 needs NumPy < 2 and protobuf 4.x; TensorFlow 2.18.1 is
compatible with both and has Windows CPU wheels for Python 3.11. The full pinned list
(`backend/requirements.txt`) was checked to resolve to Windows / Python 3.11 wheels.
Streamlit-WebRTC was **not** used: the old project's "LED on but no video" and endless loading
problems came from that WebRTC layer and Streamlit reruns.

## 4. Dataset

**INCLUDE** (AI4Bharat) — Sridhar, A., Ganesan, R. G., Kumar, P., & Khapra, M. (2020).
*INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition.* ACM Multimedia 2020.
Videos: <https://zenodo.org/records/4010759> · official splits: <https://github.com/AI4Bharat/INCLUDE>.

Verified official class folders (from the official split lists):

| App name | Official label | Videos in INCLUDE | Official split (train/val/test) |
|---|---|---|---|
| Hello | `Greetings/48. Hello` | 21 | 15 / 2 / 4 |
| Happy | `Adjectives/3. happy` | 21 | 15 / 2 / 4 |
| Loud | `Adjectives/1. loud` | 21 | 15 / 2 / 4 |
| Good Morning | `Greetings/51. Good Morning` | 21 | 15 / 2 / 4 |
| Thank You | `Greetings/55. Thank you` | 21 | 15 / 2 / 4 |

* **105 videos in total** (your old prototype used 58). INCLUDE has only 21 videos per sign, so
  100–200 per class is **not available**; nothing is duplicated or synthesised to inflate the count.
* INCLUDE does **not publish signer IDs**, so a signer-independent split cannot be verified. The
  official **test** videos are kept unchanged; validation is enlarged to 3 per class with a fixed
  seed (final split 14 / 3 / 4 per class = 70 / 15 / 20 videos).
* The five old reference videos (MVI_9368 loud, MVI_9455 happy, MVI_0089 hello, MVI_0047 good
  morning, MVI_0062 thank you) are official INCLUDE **training** files.
* Check the license shown on the Zenodo record before sharing videos; this project does not
  redistribute them.

## 5. Folder structure

```
ISL_Connect_AI/
  frontend/            React app (src/components, pages, hooks, services, lib, types, __tests__)
  backend/app/         FastAPI app (main.py, config.py, schemas.py, routes/, services/)
  ml/                  ONE shared preprocessing + dataset, training, evaluation scripts
     preprocessing.py  the only feature code (used by training AND the live backend)
     landmarks.py      MediaPipe Tasks extraction (hands + pose)
     recognizer.py     live decision rules (also used by calibration and tests)
  dataset/raw/         INCLUDE videos (Category/NN. label/MVI_xxxx.MOV)
  dataset/manifests/   manifest.csv, split_manifest.json
  dataset/metadata/    target classes, official split lists, source/citation
  processed_data/      per-video landmark features (.npz) + X.npy/y.npy per split
  models/pretrained/   MediaPipe hand_landmarker.task, pose_landmarker_lite.task
  models/trained/      isl_model.keras, labels.json, preprocessing.json, recognizer.json ...
  gesture_practice/    Learn Signs videos (mp4), contact sheets, manifest.json
  reports/             evaluation.json, curves, confusion matrix, dataset_summary.json ...
  tests/               pytest suite (+ tests/assets: Google MediaPipe sample photos)
  scripts/             setup.ps1, start.ps1, stop.ps1, train.ps1, evaluate.ps1
```

## 6. Installation (Windows 10/11)

**Using VS Code (easiest):** unzip, then *File → Open Folder…* → choose `ISL_Connect_AI`.
Install the recommended extensions when asked. Open *Terminal → Run Task…* and run, in order:
**1. Setup (first time)** → **2. Get dataset + train + evaluate** → **3. Run app (backend + frontend)**,
then open <http://localhost:5173> in Chrome or Edge. Stop the app with the bin icon in the terminal panel.
After setup, choose the interpreter `.venv` if VS Code asks (*Ctrl+Shift+P → Python: Select Interpreter*).

**Using PowerShell directly:**

You need **Python 3.11** (<https://www.python.org/downloads/release/python-3119/>, tick *Add
python.exe to PATH*) and **Node.js LTS** (<https://nodejs.org>). Chrome or Edge for the app.

Open **PowerShell** (Start menu → type *PowerShell*). In this guide this is called *Terminal 1*.

```powershell
cd C:\path\to\ISL_Connect_AI
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

This creates `.venv` (a private Python just for this project — nothing is installed globally),
installs the Python packages, downloads the two MediaPipe model files if missing, and runs
`npm ci` in `frontend`.

## 7. Dataset preparation, training and evaluation

Everything below runs in *Terminal 1* from the project folder. The one-command way:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train.ps1
```

If you still have the videos from your old project, copy them in first (originals are never changed):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train.ps1 -SourceDir "D:\old_ISL_project\dataset\raw"
```

`train.ps1` asks before downloading and before training. The individual steps are:

| Step | Command | What happens |
|---|---|---|
| 1 | `.venv\Scripts\python.exe -m ml.download_dataset` | Reads Zenodo's archive index and downloads **only the 105 needed videos** (not the whole multi-GB archives). Shows size and asks first. CRC-checked, resumable — just run again if interrupted. `--method full` downloads whole archives instead. |
| 2 | `.venv\Scripts\python.exe -m ml.prepare_dataset` | Manifest (`dataset/manifests/manifest.csv`), integrity check, SHA-256 duplicate and near-duplicate check, reproducible split, `reports/dataset_summary.json`. |
| 3 | `.venv\Scripts\python.exe -m ml.extract_features` | MediaPipe on every video (15 frames/s, 640 px) → `processed_data/<split>/*.npz`. Shows progress. |
| 4 | `.venv\Scripts\python.exe -m ml.train_model` | Real `model.fit()` with EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, seed 42, max 50 epochs. Add `--compare` to also try small LSTM and GRU (choice by **validation** accuracy). An existing model is backed up to `models/previous/` first. |
| 5 | `.venv\Scripts\python.exe -m ml.calibrate_thresholds` | Picks confidence threshold + stability on **validation** videos by streaming them through the live rules. |
| 6 | `.venv\Scripts\python.exe -m ml.evaluate_model` | Held-out **test** accuracy, loss, precision, recall, F1 (macro/weighted), per class, confusion matrix, latency. |
| 7 | `.venv\Scripts\python.exe -m ml.test_reference_videos --all-test` | Whole pipeline on the real reference + test videos → `reports/reference_video_results.csv`. |
| 8 | `.venv\Scripts\python.exe -m ml.prepare_practice` | Learn Signs mp4 copies, 6-frame contact sheets, practice notes. |

Expected time on a laptop CPU: download depends on internet (~1 GB); extraction ~3–8 min;
training ~5–20 min.

## 8. Starting the app

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

It starts the backend (<http://127.0.0.1:8000>) and the frontend (<http://localhost:5173>), waits
until the backend is healthy, opens your browser and keeps running. **Press ENTER in that window
to stop both.** If the window was closed, stop them with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\stop.ps1
```

Only the two processes started by `start.ps1` are stopped; other Python or Node programs are not touched.

Manual start (two terminals), if you prefer:

*Terminal 1 — backend*
```powershell
cd C:\path\to\ISL_Connect_AI\backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

*Terminal 2 — frontend*
```powershell
cd C:\path\to\ISL_Connect_AI\frontend
npm run dev
```
Then open <http://localhost:5173> in Chrome or Edge. Stop each with `Ctrl + C`.

## 9. Using the app

**Start Camera → Show a sign → Read the words → Speak Aloud.**

1. On *Translate* press **Start Camera** and allow camera access.
2. Sit back so your head, shoulders and both hands are visible.
3. Start with hands resting, sign at normal speed, lower your hands.
4. The word appears under **Your Words**. Press **Speak Aloud** or tick **Auto Speak**.

To repeat the same sign, lower your hands briefly between signs (this is how the app tells a
new sign from a held one). *Learn Signs* shows each sign; *Help* has troubleshooting; *Project
Details* shows the measured results.

## 10. Tests

*Terminal 1:*
```powershell
.venv\Scripts\python.exe tests\run_all.py
```
```powershell
cd frontend
npm test
```

`run_all.py` also writes `reports/test_results.json` (shown on Project Details). Tests cover
preprocessing, landmark extraction on **real photos**, handedness/mirroring, temporal sampling,
model shapes and save/load, model-file verification, decision rules (buffer, no-hand, confidence,
stability, duplicate prevention, cooldown), WebSocket protocol and limits, REST API, CORS,
dataset lists and the selective downloader, camera lifecycle and speech state.
Camera, speaker and OpenCV-camera tests use **mocks** — they prove the logic, not your hardware.

## 11. Manual hardware verification checklist

Tick these on your own laptop (automated tests cannot check real hardware):

- [ ] Camera opens after pressing Start Camera, and real video is visible (not just the LED)
- [ ] Stop Camera turns the camera (and LED) off; Restart brings it back
- [ ] Switching camera in Camera settings works; leaving Translate turns the camera off
- [ ] Hand landmarks (yellow/pink) and body landmarks (blue) appear on you and line up
- [ ] Diagnostics: Backend WebSocket = open, Processing FPS ≈ 8–12, Buffer frames fills up
- [ ] Raw prediction and top-3 change as you sign (the model really runs)
- [ ] Each of the 5 signs is accepted at least sometimes; note how often in a table
- [ ] Recognized text updates; a held sign is written only once
- [ ] Speak Aloud and Test speech are audible; Auto Speak speaks each new word once
- [ ] Copy, Undo, Clear, Save work
- [ ] Learn Signs videos play; Project Details shows reports and charts
- [ ] With the backend stopped, the camera still works and the status says "Recognition service disconnected"
- [ ] Nothing ever loads forever (camera errors appear within ~8 seconds)

## 12. Results

Results are produced on **your** machine by `scripts\train.ps1` and are read by the app from
`reports/`. They are not included here because the INCLUDE videos could not be downloaded in the
environment where this code was written (Zenodo blocked that cloud network). After training, copy
the numbers from `reports/evaluation.json` / Project Details into your report.

Previous prototype (for comparison only, not reused): 58 videos, test accuracy 70 %, validation 62.5 %.

## 13. Limitations

* Five isolated signs only; no continuous signing or ISL grammar.
* Small dataset (105 videos, 21 per sign); new people, rooms and cameras may score lower than the test set.
* No signer IDs in INCLUDE → signer overlap between splits cannot be ruled out.
* A softmax classifier always chooses one of the five; unsupported gestures can occasionally be
  accepted. Confidence, stability and hand-presence rules reduce this but cannot remove it.
* Live "confidence" is a model probability, **not** an accuracy.
* Browser voices may need internet depending on the voice; the offline pyttsx3 option uses Windows voices.
* The interface is in English only (no Tamil option was added, to avoid unverified translations).

## 14. Future improvements

More signs and signers; a recorded "no sign / other" class; continuous sign spotting; transformer
or graph models on landmarks; Tamil/Indian-language text and speech; fully in-browser inference.

## 15. Privacy

Video is processed only on this computer (backend listens on 127.0.0.1). Nothing is recorded,
uploaded or stored; no account is needed. Only `gesture_practice/` is served as static files.

See also **TROUBLESHOOTING.md** and **FACULTY_DEMO_GUIDE.md**.

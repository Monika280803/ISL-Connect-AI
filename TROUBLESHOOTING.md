# Troubleshooting

Open **Developer Diagnostics** (bottom of the Translate page) first: it shows the exact reason.

## Setup

| Problem | Fix |
|---|---|
| `running scripts is disabled on this system` | Use the full command: `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1` |
| `Python 3.11 was not found` | Install Python 3.11 (tick *Add python.exe to PATH*), close and reopen PowerShell. |
| pip fails building a package | You are probably not on Python 3.11 64-bit. Delete `.venv` and run setup again with 3.11. |
| `npm` not found | Install Node.js LTS, reopen PowerShell. |
| TensorFlow DLL error on import | Install the *Microsoft Visual C++ Redistributable (x64)* from Microsoft, restart. |

## Dataset

| Problem | Fix |
|---|---|
| `Zenodo returned HTTP 403/429` | Zenodo is busy or blocks your network. Wait and run the same command again (it resumes). Try another network. |
| `server ignored the Range header` | Run `.venv\Scripts\python.exe -m ml.download_dataset --method full` (downloads whole archives; needs much more disk). |
| Some videos `NOT FOUND in archives` | Check the archive names on the Zenodo page; report them in your project as missing. |
| `near-duplicate ... too many to trust` | Normal for INCLUDE (same room/background). Nothing was moved; it is only a warning. |

## Camera

| Message / symptom | Cause and fix |
|---|---|
| "Camera permission was blocked" | Click the camera icon in the address bar → Allow → Try again. Windows Settings → Privacy & security → Camera → allow apps and desktop apps. |
| "The camera is being used by another app" | Close Zoom/Teams/Camera app/other browser tabs, then Restart. |
| "The camera turned on but no picture arrived" | The old project's problem. Close other camera apps; check the privacy shutter/F-key; Restart. If it persists: Camera settings → *Computer camera via app (fallback)*. |
| Camera works only on `localhost` | Browsers allow cameras only on secure origins. Always use `http://localhost:5173`, not an IP address. |
| Picture is mirrored/not mirrored | Camera settings → Mirror the preview. This never changes what the model sees. |

## Recognition

| Diagnostics rejection reason | Meaning and fix |
|---|---|
| `model_not_loaded` | No trained model. Run `scripts\train.ps1`, then restart the app. |
| `buffer_filling` | Normal for the first ~2 s after starting the camera. |
| `no_hands` | Hands not visible enough. Move back, improve light, keep hands in frame. |
| `low_confidence` | The model is unsure. Compare with the Learn Signs video; sign at normal speed; full upper body in view. |
| `unstable` | The prediction keeps changing; hold the sign's movement steady and complete it. |
| `holding_same_sign` | Same sign still being held — lower your hands to sign it again. |
| `cooldown` | A word was accepted less than 1 s ago. |
| Works on videos but not live | Check lighting, distance and that both shoulders are visible (features are scaled by shoulder width). Signer variation is real: INCLUDE has few signers. |

## Backend / speech

| Problem | Fix |
|---|---|
| "Recognition service disconnected" | Backend not running. Start with `scripts\start.ps1`; see `.run\backend.err.log`. The app reconnects automatically. |
| `Port 8000 is already in use` | Run `scripts\stop.ps1`. If still busy, another program uses the port; close it. |
| No sound | Mute off? Volume up? Click on the page once (browser rule), press *Test speech*. Pick a voice marked "on this computer", or Speech settings → *Computer speech, offline*. |

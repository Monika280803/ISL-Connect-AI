# Faculty Demonstration Guide — ISL Connect AI

Before the review: run `scripts\train.ps1` once (so real reports exist), then `scripts\start.ps1`.
Keep VS Code (or File Explorer) open on the project folder next to the browser.

## Where to show each item

| Item | Where |
|---|---|
| Original dataset videos | `dataset/raw/Greetings/48. Hello/…MOV` etc. (play one) |
| Dataset source and citation | `dataset/metadata/dataset_source.json`, Zenodo record JSON `dataset/metadata/zenodo_record_4010759.json`, README §4 |
| Official class labels / splits | `dataset/metadata/target_classes.json`, `dataset/metadata/include_official/*.txt` |
| Dataset manifest | `dataset/manifests/manifest.csv` (path, label, class, signer note, duration, frames, split, integrity, SHA-256) |
| Dataset summary | `reports/dataset_summary.json`; Project Details → dataset chart |
| Train / validation / test split | `dataset/manifests/split_manifest.json`; logic in `ml/prepare_dataset.py` |
| Processed numerical features | `processed_data/train/*.npz` and `processed_data/train/X.npy` — load in Python: `np.load('processed_data/train/X.npy').shape` → `(70, 30, 225)` |
| MediaPipe landmark extraction code | `ml/landmarks.py` → `LandmarkExtractor.process()` |
| Feature normalisation (shared) | `ml/preprocessing.py` → `frame_to_features()`, `resample_sequence()` |
| Same code used live | `backend/app/services/session_manager.py` imports `ml.preprocessing` and `ml.recognizer` |
| LSTM architecture | `ml/model.py` → `build_lstm()`; `models/trained/model_summary.txt` |
| `model.fit()` training code | `ml/train_model.py` → `train_one()` |
| Actual epoch history | `reports/training_history.json`; `reports/accuracy_curve.png`, `loss_curve.png`; Project Details curves |
| Saved trained model | `models/trained/isl_model.keras`, `labels.json`, `preprocessing.json`, `recognizer.json`, `training_config.json` |
| Accuracy calculation | `ml/evaluate_model.py` (`accuracy_score` on the **test** split) |
| Precision, recall, F1 | `ml/evaluate_model.py`; `reports/classification_report.csv`; `reports/evaluation.json` |
| Confusion matrix | `reports/confusion_matrix.png`; Project Details |
| Threshold calibration (validation only) | `ml/calibrate_thresholds.py`; `reports/calibration.json` |
| End-to-end video test | `ml/test_reference_videos.py`; `reports/reference_video_results.csv` |
| Automated tests | `tests/` (pytest), `frontend/src/__tests__/` (Vitest); `reports/test_results.json` |
| Live camera demonstration | Translate → Start Camera (show landmarks, Diagnostics) |
| Recognized text | Translate → Your Words |
| Speech output | Speak Aloud / Auto Speak |

## Suggested demo order (8–10 minutes)

1. **Translate page**: Start Camera → landmarks appear. Perform *Hello*, *Thank You*, *Good Morning*.
   Show the words appear, press **Speak Aloud**, show Undo/Copy.
2. Open **Developer Diagnostics**: frames, buffer (30 frames), top-3 probabilities, threshold, rejection reason.
3. **Learn Signs**: play one reference video and its six-frame strip.
4. **Project Details**: dataset distribution, split, curves, confusion matrix, test metrics.
5. Code walk-through using the table above (dataset → features → model.fit → evaluation).

## Short presentation script

> "Good morning. Our project is ISL Connect AI, a real-time Indian Sign Language detection system
> using deep learning. Many ISL users find it hard to communicate with people who do not know
> sign language. Our system reads signs from an ordinary laptop webcam and turns them into text
> and speech.
>
> We used the INCLUDE dataset from AI4Bharat. For our five signs — Hello, Happy, Loud, Good
> Morning and Thank You — it contains 105 videos, 21 per sign. We kept the dataset's official test
> videos aside and never used them for training, model selection or threshold tuning.
>
> For every frame, Google MediaPipe finds 21 points on each hand and 33 body points. We centre
> these on the shoulders and divide by shoulder width, so the person's size and position do not
> matter. That gives 225 numbers per frame. We sample 30 frames by time, so a sign is a 30 × 225
> sequence. An LSTM network — two LSTM layers with dropout and a softmax output — learns the
> movement over time. The same preprocessing file is used in training and in the live app, which
> fixes the mismatch problem we had in our earlier prototype.
>
> On the held-out test set the model achieved **[test accuracy from Project Details]**, with a macro
> F1-score of **[value]**. The confusion matrix shows **[which signs are confused]**.
>
> In the live app, the browser camera works independently of the AI server. Frames go over a
> WebSocket to a local FastAPI server. A sign is accepted only when the model is confident and
> stable over several predictions, and a held sign is written only once. The words can be spoken
> with the browser's speech engine. Video never leaves the computer.
>
> Our limitations are a small dataset with few signers, only five isolated signs, and the fact that
> a classifier always chooses one of the known signs. In future we want more signs, a 'no sign'
> class, continuous signing and Indian-language speech output. Thank you."

Replace the bracketed values with the real numbers from `reports/evaluation.json`. Do not quote
live confidence percentages as accuracy.

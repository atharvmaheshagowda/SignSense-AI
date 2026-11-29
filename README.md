# AI Sign Language Detector (Offline)

An offline, CPU-based AI Sign Language Detector built with Python, OpenCV, MediaPipe, and NumPy.

## Project Rules

- 100% offline execution (no external AI APIs, no cloud inference, no API keys)
- All computer vision and ML inference run locally on CPU
- Target environment: Windows with Python 3.12 (`.venv`)

## Project Structure

```text
AI-Sign-Language-Detector/
├── app.py
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── camera.py
│   └── hand_detector.py
├── tests/
│   ├── test_camera.py
│   └── test_hand_detector.py
├── models/
│   └── hand_landmarker.task
├── data/
│   └── raw/
└── scripts/
```

## Setup

1. Activate the virtual environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. Dependencies (`opencv-python`, `mediapipe`, `numpy`) are listed in `requirements.txt`.

3. MediaPipe Hand Landmarker asset:
   - `models/hand_landmarker.task` is Google's official MediaPipe Hand Landmarker model bundle stored locally for offline inference.

## Phase 2: Real-Time Hand Landmark Detection

Run the live webcam hand landmark detector:

```powershell
.\.venv\Scripts\python.exe app.py
```

- Detects up to 2 hands simultaneously (21 landmarks per hand) and draws the hand skeleton.
- Displays FPS, number of hands detected, handedness (`Left` / `Right`), or `No hand detected`.
- Press **Q** to exit safely and release the webcam.

## Phase 3: Build Labeled Landmark Dataset

1. **Collect labeled hand landmark samples** (24 static ASL classes: `A`–`Y` excluding `J` and `Z`):

   ```powershell
   .\.venv\Scripts\python.exe scripts/collect_dataset.py
   ```

   - Press `A`–`Y` (or `Shift+Q` / `TAB` for `Q`) to select a class (`J` and `Z` are excluded).
   - Press `SPACE` to start or pause collection.
   - Press `q` (lowercase) or `ESC` to exit safely.

2. **Inspect dataset quality and balance**:

   ```powershell
   .\.venv\Scripts\python.exe scripts/inspect_dataset.py
   ```

## Phase 4: Train and Evaluate Sign Classifier

Train and compare `RandomForestClassifier` and `SVC (RBF)` on `data/raw/landmarks.csv` (70% train / 15% validation / 15% held-out test):

```powershell
.\.venv\Scripts\python.exe scripts/train_model.py
```

Outputs:
- `models/sign_classifier.joblib` — Selected trained model
- `models/model_metadata.json` — Model type, labels, feature count, dataset size, metrics, and random seed
- `reports/evaluation_report.txt`, `reports/evaluation_metrics.json`, `reports/confusion_matrix.png`

## Phase 5: Real-Time Sign Recognition

Launch the live offline ASL sign recognition application:

```powershell
.\.venv\Scripts\python.exe app.py
```

- **Supported letters**: 24 static ASL alphabet classes (`A`–`Y`, excluding `J` and `Z`).
- **Model loading**: `SignRecognizer` loads `models/sign_classifier.joblib` and validates `models/model_metadata.json` once at startup (no retraining or external API calls).
- **Confidence & smoothing**: Uses `predict_proba()` with a confidence threshold (`0.60`, displaying `Uncertain` below threshold) and a rolling prediction window (`8` frames, `5`-frame consensus) that resets immediately when no hand is detected.
- **Keyboard controls**:
  - `SPACE`: Append the current stable letter to the text buffer
  - `BACKSPACE`: Remove the last character
  - `ENTER`: Insert a space
  - `C`: Clear the text buffer
  - `Q` (or `ESC`): Exit safely and release the webcam
- **Current limitations**: Recognizes static ASL letters only (`J` and `Z` require motion); trained on single-session/single-user webcam data, so accuracy may vary under different lighting, backgrounds, or hand orientations.

## Phase 6: SignSense AI Desktop Application

Launch the polished dark-themed Tkinter desktop application:

```powershell
.\.venv\Scripts\python.exe desktop_app.py
```

- **Features**: Live mirrored camera preview with MediaPipe hand skeleton, large predicted-letter display, stable sign indicator, confidence percentage (`Uncertain` below threshold), real-time FPS, hand detection status, Start/Stop camera controls, and interactive text builder.
- **Standalone OpenCV app** (Phase 5): Still available via `.\.venv\Scripts\python.exe app.py`.
- **Keyboard shortcuts**:
  - `SPACE`: Add current stable letter
  - `BACKSPACE`: Delete last character
  - `ENTER`: Insert a space
  - `C`: Clear text buffer
  - `Q` or `ESC`: Exit safely and release the webcam
- **Offline operation**: Runs 100% locally on CPU using `models/hand_landmarker.task` and `models/sign_classifier.joblib` with no external APIs or internet calls.
- **Current limitations**: Supports the 24 static ASL alphabet letters (`J` and `Z` excluded) for the primary detected hand; accuracy can vary under lighting or background conditions different from the training session.

## Phase 7: Recognition Modes, Dynamic Collection & LSTM Training

- **Recognition Modes**: Switch between **Auto**, **Static**, and **Dynamic** in the desktop UI (`desktop_app.py`).
- **Dynamic Dataset Collection**:
  - Select or enter a dynamic sign label (including `NO_SIGN` / `NONE`, `HELLO`, `THANK_YOU`, `J`, `Z`, etc.).
  - Click **Start Rec** to record a temporal sequence of 63-feature hand landmarks, and **Stop & Save** (or wait for the 2.5s auto-stop) to save a validated JSON sample under `data/dynamic/raw/<LABEL>/<sample_id>.json`.
- **Inspect Dynamic Dataset**:
  ```powershell
  .\.venv\Scripts\python.exe scripts/inspect_dynamic_dataset.py
  ```
- **Train Dynamic LSTM Classifier**:
  ```powershell
  .\.venv\Scripts\python.exe scripts/train_dynamic_model.py
  ```
  Exports `models/dynamic_sign_model.keras`, `models/dynamic_sign_metadata.json`, and evaluation reports/curves in `reports/`.
- **Phase 7.4 Refinement & Offline Speech**:
  - `NO_SIGN` is suppressed as a background rejection class (never appended or spoken).
  - `DuplicateSignGuard` + temporal smoothing prevent repeated commits while allowing re-signing after a pause/reset.
  - `SpeechManager` provides non-blocking offline Windows Speech Synthesis (`System.Speech`) with **Speak Text**, **Stop Speech**, and **Auto-Speak** controls.

- **Phase 7.5 Validation & Session Evaluation**:
  ```powershell
  .\.venv\Scripts\python.exe scripts/validate_signsense.py
  .\.venv\Scripts\python.exe scripts/evaluate_by_session.py
  ```
  Detailed findings and latency benchmarks are saved in `reports/phase7_5_validation_report.md`.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

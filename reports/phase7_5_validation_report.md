# Phase 7.5 — Real-World Validation and Reliability Report

## 1. Validation Scope & Methodology

This report separates **automated verification** (run via `scripts/validate_signsense.py` and `unittest`) from **manual interactive webcam checks** (requiring live user hand gestures in `desktop_app.py`).

- **Automated validation script**: `.\.venv\Scripts\python.exe scripts/validate_signsense.py --frames 30`
- **Session-grouped evaluator**: `.\.venv\Scripts\python.exe scripts/evaluate_by_session.py`
- **Automated unit & regression suite**: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`

---

## 2. Automated & Hardware-Measured Results

| Check | Method | Result | Observed Details |
| :--- | :--- | :--- | :--- |
| Static Recognition (`SignRecognizer`) | Automated (24 samples from `data/raw/landmarks.csv`) | **PASS** | `24/24` correct across `A`–`Y` (excl. `J`, `Z`) |
| Dynamic Recognition & `NO_SIGN` | Automated (real JSON sequences from `data/dynamic/raw/`) | **PASS** | `HELLO` (`0.9187`, confident), `THANK_YOU` (`0.9704`, confident), `NO_SIGN` (`0.6156`, `is_confident=False` suppressed) |
| `AUTO` Mode Routing | Automated (`ModeManager` + `MotionDetector`) | **PASS** | Stationary pose → `STATIC`; sustained motion → `DYNAMIC` |
| Duplicate Sign Prevention | Automated (`DuplicateSignGuard`) | **PASS** | Continuous hold blocked; `NO_SIGN` / hand-drop reset allows intentional re-signing |
| Mixed Sentence Construction | Automated (`SentenceBuilder`) | **PASS** | `HI` + `HELLO` + `NO_SIGN` (rejected) + `A` → `"HI HELLO A"`; `undo()` → `"HI HELLO"`; `clear()` → `""` |
| Offline Speech & Cancellation | Automated (`SpeechManager` mock backend) | **PASS** | `NO_SIGN` filtered; `"HELLO"` queued/spoken; `stop()` drains queue and invokes stop |
| Camera Loss, Recovery & Shutdown | Automated (mocked `CameraError` + recovery) | **PASS** | `CameraError` raised on disconnect, `stop_camera()` resets state, `start_camera()` recovers cleanly |
| Live Webcam + MediaPipe Pipeline | Real Hardware (`30` live frames) | **PASS** | Captured, flipped, ran `HandDetector` + `SignRecognizer`, and released camera cleanly |

### Manual Interactive Webcam Checks (Requires Human Signing in `desktop_app.py`)
The following end-to-end user behaviors are ready for live manual sign-off in `desktop_app.py` and are **not** claimed as automated gestures:
- Performing live `A`–`Y` static hand poses and confirming on-screen letter recognition and `SPACE` commit.
- Performing live `HELLO` and `THANK_YOU` dynamic gestures and confirming `AUTO` mode switching, word auto-commit, and `Auto-Speak` audio output through speakers.
- Physically unplugging/blocking a camera during an active GUI session and clicking **Start Camera** after reconnecting.

---

## 3. Performance Measurements (CPU, Windows)

Measured via `scripts/validate_signsense.py --frames 30`:

- **Live Webcam FPS**: **`31.04 FPS`** average (across 30 frames)
- **End-to-End Frame Pipeline Latency** (capture + flip + MediaPipe `HandLandmarker` + feature extraction + inference): **`56.43 ms`** average (`max = 771.89 ms` on initial warmup frame)
- **Static SVM Inference Latency**: **`3.22 ms`** average (`max = 55.86 ms`)
- **Dynamic LSTM Inference Latency** (after `@tf.function` graph compilation): **`9.02 ms`** average (`max = 10.95 ms`)

---

## 4. Session-Based Evaluation & Dataset Limitation

Checked via `scripts/evaluate_by_session.py` against `data/dynamic/raw/`:

- **Session distribution**:
  - `session_20261128_134726`: `HELLO` (`30`), `NO_SIGN` (`21`)
  - `session_20261128_142906`: `THANK_YOU` (`31`)
- **Finding**: **The existing dynamic dataset does NOT have enough independent sessions for a reliable session-based evaluation (`reliable_session_evaluation: false`).**
  - Every class (`HELLO`, `NO_SIGN`, `THANK_YOU`) appears in **only 1 collection session**.
  - Holding out either session leaves the training set completely missing one or two of the three classes (`THANK_YOU` or `HELLO`/`NO_SIGN`), making held-out-session evaluation impossible without collecting additional multi-session data.
  - Because `THANK_YOU` was recorded in a separate session from `HELLO`/`NO_SIGN`, the previously reported 92.31% random-split test accuracy may partially reflect session-specific factors (lighting, distance, hand orientation) rather than true cross-session generalization.

---

## 5. Auto-Mode Routing & Stationary ASL Word Limitation

- `MotionDetector` routes frames based on mean Euclidean landmark displacement (`enter_dynamic_threshold=0.025`, `exit_dynamic_threshold=0.012`, hysteresis + `0.75s` cooldown).
- **Identified routing limitation**: Stationary ASL word signs (or gestures held with minimal wrist/finger displacement) stay below `enter_dynamic_threshold` and therefore route to **`STATIC`** in `AUTO` mode, where the SVM attempts to match one of the 24 static letters (or outputs `Uncertain`). Conversely, moving the hand quickly into frame to form a static letter briefly routes through `DYNAMIC` until motion settles + cooldown expires.
- **Mitigation**: Manual **Static** and **Dynamic** modes remain strictly locked so users can select **Dynamic** explicitly for low-motion word signs.

---

## 6. Bugs Discovered and Fixed in Phase 7.5

1. **Dynamic Smoother Double-Counting on Skipped Cadence Frames (`src/ui.py`)**:
   - *Bug*: When `RecognitionSession.process_next_frame()` skipped TensorFlow inference within `dynamic_inference_interval` (`0.20s`), it still pushed the cached `_last_dynamic_prediction` into `dynamic_smoother.update(...)` on every webcam frame (~30 FPS), causing a single LSTM inference to satisfy `min_consensus=3` immediately.
   - *Fix*: `dynamic_smoother.update(...)` now runs only when fresh dynamic inference executes; intermediate frames reuse `dynamic_smoother.stable_label`.
   - *Regression test*: `test_dynamic_inference_cadence_and_auto_commit_without_duplicates` in `tests/test_phase7_4_refinement.py`.
2. **DuplicateSignGuard Reset on `Uncertain` & Mode/Camera Transitions (`src/sign_recognizer.py`, `src/ui.py`)**:
   - *Bug*: `DuplicateSignGuard.should_accept("Uncertain")` cleared `_awaiting_reset`, and `set_mode()` / `start_camera()` / `stop_camera()` did not explicitly clear/reset the guard state.
   - *Fix*: Only `None` or background labels (`NO_SIGN`, `NONE`) or explicit `notify_reset()` unlock repeated signing; camera start/stop and mode transitions reset the guard cleanly.
   - *Regression test*: `test_uncertain_does_not_reset_duplicate_guard` in `tests/test_phase7_5_validation.py`.

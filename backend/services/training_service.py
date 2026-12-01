"""Managed safe background training service for the dynamic LSTM classifier."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

import numpy as np

from backend.core.config import PROJECT_ROOT
from src.dynamic_dataset_collector import DEFAULT_DYNAMIC_DATA_DIR
from src.dynamic_sign_recognizer import (
    DEFAULT_DYNAMIC_METADATA_PATH,
    DEFAULT_DYNAMIC_MODEL_PATH,
    DynamicSignRecognizer,
    DynamicSignRecognizerError,
)
from src.landmark_features import NUM_FEATURES

logger = logging.getLogger("signsense.backend.training")

TRAIN_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "train_dynamic_model.py"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
MAX_LOG_LINES = 200


class TrainingConflictError(RuntimeError):
    """Raised when attempting to start dynamic training while a job is already running."""


def _make_validation_landmarks() -> list[tuple[float, float, float]]:
    """Build deterministic 21-point synthetic hand landmarks with non-zero scale."""
    return [
        (0.30 + (i % 5) * 0.04, 0.30 + (i // 5) * 0.05, -0.01 * (i % 3))
        for i in range(21)
    ]


def _validate_staged_dynamic_model(
    staged_model_path: Path,
    staged_metadata_path: Path,
) -> Dict[str, Any]:
    """Validate staged model, metadata, and real production-contract inference."""
    if not staged_model_path.is_file() or staged_model_path.stat().st_size == 0:
        raise ValueError("Trained model file is missing or empty.")
    if not staged_metadata_path.is_file():
        raise ValueError("Trained metadata JSON file is missing.")

    meta = json.loads(staged_metadata_path.read_text(encoding="utf-8"))
    labels = meta.get("class_labels", [])
    if not isinstance(labels, list) or len(labels) < 2:
        raise ValueError("Trained model metadata must define at least 2 classes.")

    eval_metrics = meta.get("evaluation_metrics", {})
    test_acc = eval_metrics.get("test_accuracy")
    if not isinstance(test_acc, (int, float)) or not (0.0 <= float(test_acc) <= 1.0):
        raise ValueError("Trained metadata missing valid evaluation_metrics.test_accuracy.")

    recognizer = DynamicSignRecognizer(
        model_path=staged_model_path,
        metadata_path=staged_metadata_path,
    )
    if not recognizer.is_trained:
        raise ValueError(
            "DynamicSignRecognizer reported is_trained=False after loading staged model."
        )

    # Exercise the exact production preprocessing + inference contract end-to-end
    dummy_landmarks = _make_validation_landmarks()
    for _ in range(recognizer.min_sequence_length):
        recognizer.push_landmarks(dummy_landmarks)

    prepared = recognizer.prepare_model_input()
    expected_shape = (1, recognizer.sequence_length, NUM_FEATURES)
    if prepared.shape != expected_shape or prepared.dtype != np.float32:
        raise ValueError(
            f"Prepared input tensor mismatch: got shape={prepared.shape}, dtype={prepared.dtype}, "
            f"expected shape={expected_shape}, dtype=float32."
        )

    result = recognizer.predict_sequence()
    recognizer.reset()

    if result.raw_label not in recognizer.class_labels:
        raise ValueError(
            f"Staged inference predicted invalid class '{result.raw_label}' "
            f"not in {recognizer.class_labels}."
        )
    if result.score_type != "probability" or result.score is None or not math.isfinite(result.score):
        raise ValueError(
            f"Staged inference returned invalid probability score: {result.score}."
        )
    if not (0.0 <= float(result.score) <= 1.0):
        raise ValueError(
            f"Staged inference probability out of [0, 1] bounds: {result.score}."
        )

    return meta


class TrainingService:
    """Executes scripts/train_dynamic_model.py in a staged background process."""

    def __init__(
        self,
        *,
        data_dir: Path = DEFAULT_DYNAMIC_DATA_DIR,
        model_output_path: Path = DEFAULT_DYNAMIC_MODEL_PATH,
        metadata_output_path: Path = DEFAULT_DYNAMIC_METADATA_PATH,
        reports_dir: Path = DEFAULT_REPORTS_DIR,
        script_path: Path = TRAIN_SCRIPT_PATH,
        on_model_updated: Optional[Callable[[], None]] = None,
        runner_fn: Optional[
            Callable[[List[str], Callable[[str], None]], int]
        ] = None,
        validator_fn: Callable[[Path, Path], Dict[str, Any]] = _validate_staged_dynamic_model,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.model_output_path = Path(model_output_path)
        self.metadata_output_path = Path(metadata_output_path)
        self.reports_dir = Path(reports_dir)
        self.script_path = Path(script_path)
        self.on_model_updated = on_model_updated
        self._runner_fn = runner_fn
        self._validator_fn = validator_fn

        self._lock = threading.RLock()
        self._worker: Optional[threading.Thread] = None
        self._status: str = "idle"  # idle | running | validating | succeeded | failed
        self._job_id: Optional[str] = None
        self._started_at: Optional[str] = None
        self._finished_at: Optional[str] = None
        self._start_perf: Optional[float] = None
        self._elapsed_seconds: float = 0.0
        self._epochs: int = 80
        self._batch_size: int = 8
        self._validation_passed: Optional[bool] = None
        self._model_reloaded: Optional[bool] = None
        self._error_stage: Optional[str] = None
        self._error: Optional[str] = None
        self._logs: List[str] = []

    def _append_log(self, line: str) -> None:
        cleaned = line.rstrip()
        if not cleaned:
            return
        with self._lock:
            self._logs.append(cleaned)
            if len(self._logs) > MAX_LOG_LINES:
                self._logs = self._logs[-MAX_LOG_LINES:]

    def get_status(self) -> Dict[str, Any]:
        """Return current dynamic training job status and real log tail."""
        with self._lock:
            elapsed = (
                round(time.perf_counter() - self._start_perf, 2)
                if self._status in {"running", "validating"} and self._start_perf is not None
                else round(self._elapsed_seconds, 2)
            )
            return {
                "status": self._status,
                "job_id": self._job_id,
                "started_at": self._started_at,
                "finished_at": self._finished_at,
                "elapsed_seconds": elapsed,
                "epochs": self._epochs,
                "batch_size": self._batch_size,
                "validation_passed": self._validation_passed,
                "model_reloaded": self._model_reloaded,
                "error_stage": self._error_stage,
                "error": self._error,
                "logs": list(self._logs),
            }

    def start_dynamic_training(
        self,
        *,
        epochs: int = 80,
        batch_size: int = 8,
    ) -> Dict[str, Any]:
        """Launch a managed background dynamic LSTM training job safely."""
        with self._lock:
            if self._status in {"running", "validating"}:
                raise TrainingConflictError(
                    "Dynamic model training is already in progress."
                )

            self._status = "running"
            self._job_id = f"train_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            self._started_at = datetime.now(timezone.utc).isoformat()
            self._finished_at = None
            self._start_perf = time.perf_counter()
            self._elapsed_seconds = 0.0
            self._epochs = int(epochs)
            self._batch_size = int(batch_size)
            self._validation_passed = None
            self._model_reloaded = None
            self._error_stage = None
            self._error = None
            self._logs = [
                f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] Starting dynamic LSTM training job ({self._job_id})",
                f"Parameters: epochs={self._epochs}, batch_size={self._batch_size}, data_dir={self.data_dir}",
            ]

            self._worker = threading.Thread(
                target=self._run_training_job,
                args=(self._epochs, self._batch_size),
                name="FastAPIDynamicTrainer",
                daemon=True,
            )
            self._worker.start()
            return self.get_status()

    def _default_run_subprocess(
        self, cmd: List[str], on_line: Callable[[str], None]
    ) -> int:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            on_line(line)
        return proc.wait()

    @staticmethod
    def _atomic_copy(src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_name(f".{dst.name}.tmp")
        shutil.copy2(src, tmp_dst)
        os.replace(tmp_dst, dst)

    def _run_training_job(self, epochs: int, batch_size: int) -> None:
        staging_dir = Path(tempfile.mkdtemp(prefix="signsense_train_staging_"))
        staged_model = staging_dir / "dynamic_sign_model.keras"
        staged_meta = staging_dir / "dynamic_sign_metadata.json"
        staged_reports = staging_dir / "reports"

        cmd = [
            sys.executable,
            str(self.script_path),
            "--data-dir",
            str(self.data_dir),
            "--model-out",
            str(staged_model),
            "--metadata-out",
            str(staged_meta),
            "--reports-dir",
            str(staged_reports),
            "--epochs",
            str(epochs),
            "--batch-size",
            str(batch_size),
        ]

        stage = "training"
        try:
            runner = self._runner_fn or self._default_run_subprocess
            returncode = runner(cmd, self._append_log)
            if returncode != 0:
                with self._lock:
                    reason = next(
                        (
                            line
                            for line in reversed(self._logs)
                            if "Training aborted:" in line or "ERROR" in line
                        ),
                        self._logs[-1] if self._logs else "",
                    )
                detail = f"{reason} " if reason else ""
                raise RuntimeError(
                    f"{detail}(Training process exited with non-zero status code {returncode}. Previous working model preserved.)"
                )

            stage = "validation"
            with self._lock:
                self._status = "validating"
            self._append_log("Validating staged dynamic model artifact before promotion...")

            meta = self._validator_fn(staged_model, staged_meta)
            acc = meta.get("evaluation_metrics", {}).get("test_accuracy")
            f1 = meta.get("evaluation_metrics", {}).get("macro_f1")
            self._append_log(
                f"Staged model passed validation (test_accuracy={acc:.4f}, macro_f1={f1:.4f}). Promoting atomically..."
                if isinstance(acc, (int, float)) and isinstance(f1, (int, float))
                else "Staged model passed validation. Promoting atomically..."
            )

            # Promote staged artifacts atomically
            self._atomic_copy(staged_model, self.model_output_path)
            self._atomic_copy(staged_meta, self.metadata_output_path)

            if staged_reports.is_dir():
                for filename in (
                    "dynamic_evaluation_report.txt",
                    "dynamic_confusion_matrix.png",
                    "dynamic_training_curves.png",
                ):
                    src_rep = staged_reports / filename
                    if src_rep.is_file():
                        self._atomic_copy(src_rep, self.reports_dir / filename)

            reloaded = False
            if self.on_model_updated is not None:
                res_reload = self.on_model_updated()
                reloaded = True if res_reload is None else bool(res_reload)
                self._append_log(
                    "Reloaded dynamic recognizer into live AI engine."
                    if reloaded
                    else "WARNING: Promoted model artifact, but reload returned False."
                )

            with self._lock:
                self._status = "succeeded"
                self._validation_passed = True
                self._model_reloaded = reloaded
                self._error_stage = None
                self._finished_at = datetime.now(timezone.utc).isoformat()
                if self._start_perf is not None:
                    self._elapsed_seconds = time.perf_counter() - self._start_perf
            self._append_log("Dynamic LSTM training completed successfully.")
        except (Exception, DynamicSignRecognizerError) as exc:
            logger.warning("Dynamic %s failed safely: %s", stage, exc)
            self._append_log(f"ERROR ({stage}): {exc}")
            with self._lock:
                self._status = "failed"
                self._validation_passed = False
                self._model_reloaded = False
                self._error_stage = stage
                self._error = str(exc)
                self._finished_at = datetime.now(timezone.utc).isoformat()
                if self._start_perf is not None:
                    self._elapsed_seconds = time.perf_counter() - self._start_perf
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

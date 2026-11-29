"""Non-blocking offline Windows Text-to-Speech engine using System.Speech."""

from __future__ import annotations

import base64
import queue
import subprocess
import threading
from typing import Callable, Optional

from src.sign_recognizer import IGNORED_SIGNS


class SpeechManager:
    """Thread-safe, non-blocking, serialized offline speech synthesizer."""

    def __init__(
        self,
        speak_fn: Optional[Callable[[str], None]] = None,
        stop_fn: Optional[Callable[[], None]] = None,
        rate: int = 0,
    ) -> None:
        self._custom_speak_fn = speak_fn
        self._custom_stop_fn = stop_fn
        self.rate = max(-10, min(10, int(rate)))

        self._queue: queue.Queue[Optional[str]] = queue.Queue()
        self._lock = threading.Lock()
        self._active_proc: Optional[subprocess.Popen[bytes]] = None
        self._stop_requested = threading.Event()
        self._closed = False
        self._speaking = False

        self._worker = threading.Thread(
            target=self._worker_loop, name="SignSenseSpeechWorker", daemon=True
        )
        self._worker.start()

    @property
    def is_speaking(self) -> bool:
        """Return True while an utterance is actively playing."""
        return self._speaking

    @staticmethod
    def sanitize_text(text: Optional[str]) -> str:
        """Strip ignored tokens (like NO_SIGN / Uncertain) and normalize whitespace."""
        if not text:
            return ""
        tokens = []
        for raw_token in text.split():
            if raw_token in IGNORED_SIGNS or raw_token.upper() in ("NO_SIGN", "NONE"):
                continue
            tokens.append(raw_token.replace("_", " "))
        return " ".join(tokens).strip()

    def speak(self, text: Optional[str], interrupt: bool = False) -> bool:
        """Queue text for non-blocking offline playback without overlapping."""
        if self._closed:
            return False
        cleaned = self.sanitize_text(text)
        if not cleaned:
            return False

        if interrupt:
            self.stop()

        self._stop_requested.clear()
        self._queue.put(cleaned)
        return True

    def stop(self) -> None:
        """Immediately stop active speech and clear any queued utterances."""
        self._stop_requested.set()
        self._drain_queue()
        with self._lock:
            if self._active_proc is not None and self._active_proc.poll() is None:
                try:
                    self._active_proc.terminate()
                except OSError:
                    pass
                self._active_proc = None
        if self._custom_stop_fn is not None:
            self._custom_stop_fn()
        self._speaking = False

    def shutdown(self) -> None:
        """Stop speech and shut down the background worker thread."""
        if self._closed:
            return
        self._closed = True
        self.stop()
        self._queue.put(None)
        self._worker.join(timeout=1.5)

    def _drain_queue(self) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
                if item is None:
                    self._queue.put(None)
                    break
                self._queue.task_done()
            except queue.Empty:
                break

    def _worker_loop(self) -> None:
        while True:
            text = self._queue.get()
            if text is None:
                self._queue.task_done()
                break

            try:
                if self._stop_requested.is_set():
                    continue
                self._speaking = True
                if self._custom_speak_fn is not None:
                    self._custom_speak_fn(text)
                else:
                    self._speak_windows_sapi(text)
            finally:
                self._speaking = False
                self._queue.task_done()

    def _speak_windows_sapi(self, text: str) -> None:
        escaped = text.replace("'", "''")
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Rate = {self.rate}; "
            f"$s.Speak('{escaped}'); "
            "$s.Dispose()"
        )
        encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        proc = subprocess.Popen(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-EncodedCommand",
                encoded,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
        with self._lock:
            self._active_proc = proc
        try:
            proc.wait()
        finally:
            with self._lock:
                if self._active_proc is proc:
                    self._active_proc = None

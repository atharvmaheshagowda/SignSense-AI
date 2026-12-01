"""Offline speech service wrapping src.speech.SpeechManager."""

from __future__ import annotations

from typing import Any, Dict, Optional

from src.speech import SpeechManager


class SpeechService:
    """Provides non-blocking offline Windows TTS lifecycle management."""

    def __init__(self, manager: Optional[SpeechManager] = None) -> None:
        self._manager = manager or SpeechManager()
        self._last_error: Optional[str] = None

    @property
    def is_speaking(self) -> bool:
        return self._manager.is_speaking

    @property
    def rate(self) -> int:
        return self._manager.rate

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def set_rate(self, rate: int) -> None:
        self._manager.rate = max(-10, min(10, int(rate)))

    def get_status(self) -> Dict[str, Any]:
        return {
            "available": True,
            "speaking": self._manager.is_speaking,
            "rate": self._manager.rate,
            "engine": "Windows System.Speech (Offline)",
            "last_error": self._last_error,
        }

    def speak(self, text: Optional[str], interrupt: bool = False) -> bool:
        try:
            self._last_error = None
            return self._manager.speak(text, interrupt=interrupt)
        except Exception as exc:
            self._last_error = str(exc)
            return False

    def stop(self) -> None:
        try:
            self._manager.stop()
            self._last_error = None
        except Exception as exc:
            self._last_error = str(exc)

    def shutdown(self) -> None:
        self._manager.shutdown()

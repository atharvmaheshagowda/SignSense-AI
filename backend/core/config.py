"""Configuration and structured logging for the SignSense AI FastAPI backend."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import sys
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _parse_origins(raw: str) -> List[str]:
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@dataclass(frozen=True)
class BackendSettings:
    """Localhost-first configuration for the SignSense AI backend."""

    app_name: str = "SignSense AI Backend"
    app_version: str = "8.2.0"
    host: str = field(default_factory=lambda: os.getenv("SIGNSENSE_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("SIGNSENSE_PORT", "8000")))
    cors_origins: List[str] = field(
        default_factory=lambda: _parse_origins(
            os.getenv(
                "SIGNSENSE_CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173",
            )
        )
    )
    camera_index: int = field(
        default_factory=lambda: int(os.getenv("SIGNSENSE_CAMERA_INDEX", "0"))
    )
    runtime_dir: Optional[Path] = None
    log_level: str = field(default_factory=lambda: os.getenv("SIGNSENSE_LOG_LEVEL", "INFO"))


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure structured backend logging without duplicating handlers."""
    logger = logging.getLogger("signsense.backend")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger

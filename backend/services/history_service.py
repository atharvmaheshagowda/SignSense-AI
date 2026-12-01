"""Lightweight thread-safe persistent storage for committed recognition events."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional
import uuid

logger = logging.getLogger("signsense.backend.history")

IGNORED_SIGNS = frozenset({"NO_SIGN", "NONE", "Uncertain", "Not Trained", "Collecting..."})
MAX_HISTORY_ENTRIES = 2000


class HistoryService:
    """Persists committed sign recognition events cleanly to local JSON storage."""

    def __init__(self, storage_path: Optional[Path] = None) -> None:
        self.storage_path = Path(storage_path) if storage_path is not None else None
        self._lock = threading.RLock()
        self._entries: List[Dict[str, Any]] = []
        self._corrupted_recovered = False
        self._load()

    @property
    def corrupted_recovered(self) -> bool:
        return self._corrupted_recovered

    def _load(self) -> None:
        with self._lock:
            if self.storage_path is None or not self.storage_path.is_file():
                self._entries = []
                return
            try:
                raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
                items = raw.get("entries", raw) if isinstance(raw, dict) else raw
                if not isinstance(items, list):
                    raise ValueError("History root must be a list or {entries: [...]}")
                valid: List[Dict[str, Any]] = []
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    sign = str(item.get("sign", "")).strip()
                    ts = str(item.get("timestamp", "")).strip()
                    if not sign or not ts:
                        continue
                    mode = str(item.get("mode", "AUTO")).upper()
                    pipeline = str(item.get("pipeline", "STATIC")).upper()
                    if mode not in {"AUTO", "STATIC", "DYNAMIC"}:
                        mode = "AUTO"
                    if pipeline not in {"STATIC", "DYNAMIC"}:
                        pipeline = "STATIC"
                    conf_raw = item.get("confidence")
                    conf = float(conf_raw) if isinstance(conf_raw, (int, float)) else None
                    valid.append(
                        {
                            "id": str(item.get("id") or uuid.uuid4().hex[:12]),
                            "timestamp": ts,
                            "sign": sign,
                            "confidence": conf,
                            "mode": mode,
                            "pipeline": pipeline,
                            "spoken": bool(item.get("spoken", False)),
                        }
                    )
                self._entries = valid[:MAX_HISTORY_ENTRIES]
            except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
                logger.warning(
                    "Corrupted or unreadable history file at %s (%s); recovering cleanly.",
                    self.storage_path,
                    exc,
                )
                self._corrupted_recovered = True
                try:
                    backup_path = self.storage_path.with_suffix(".corrupt.bak")
                    os.replace(self.storage_path, backup_path)
                except OSError:
                    pass
                self._entries = []
                self._save()

    def _save(self) -> None:
        if self.storage_path is None:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "entries": self._entries[:MAX_HISTORY_ENTRIES]}
        tmp_path = self.storage_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.storage_path)

    def record_event(
        self,
        *,
        sign: Optional[str],
        mode: str,
        pipeline: str,
        confidence: Optional[float],
        spoken: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Persist one committed sign event (ignores background/uncertain outputs)."""
        if not sign:
            return None
        cleaned = str(sign).strip()
        if not cleaned or cleaned in IGNORED_SIGNS or cleaned.upper() in ("NO_SIGN", "NONE"):
            return None

        norm_mode = mode.upper() if mode.upper() in {"AUTO", "STATIC", "DYNAMIC"} else "AUTO"
        norm_pipe = pipeline.upper() if pipeline.upper() in {"STATIC", "DYNAMIC"} else "STATIC"
        conf_val = round(float(confidence), 4) if confidence is not None else None
        now_dt = datetime.now(timezone.utc)

        with self._lock:
            # Guard against duplicate immediate double-writes within 0.35s
            if self._entries:
                latest = self._entries[0]
                if latest["sign"] == cleaned and latest["pipeline"] == norm_pipe:
                    try:
                        prev_dt = datetime.fromisoformat(latest["timestamp"])
                        if abs((now_dt - prev_dt).total_seconds()) < 0.35:
                            return None
                    except ValueError:
                        pass

            entry = {
                "id": f"hist_{now_dt.strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:6]}",
                "timestamp": now_dt.isoformat(),
                "sign": cleaned,
                "confidence": conf_val,
                "mode": norm_mode,
                "pipeline": norm_pipe,
                "spoken": bool(spoken),
            }
            self._entries.insert(0, entry)
            if len(self._entries) > MAX_HISTORY_ENTRIES:
                self._entries = self._entries[:MAX_HISTORY_ENTRIES]
            self._save()
            return dict(entry)

    def list_entries(
        self,
        *,
        sign: Optional[str] = None,
        pipeline: Optional[str] = None,
        date: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> tuple[List[Dict[str, Any]], int]:
        """Return filtered recognition history entries along with total unfiltered count."""
        with self._lock:
            total = len(self._entries)
            items = list(self._entries)

        if sign:
            q = sign.strip().lower()
            items = [item for item in items if q in item["sign"].lower()]
        if pipeline and pipeline.upper() in {"STATIC", "DYNAMIC"}:
            target = pipeline.upper()
            items = [item for item in items if item["pipeline"] == target]
        if date:
            target_date = date.strip()
            items = [
                item for item in items if str(item["timestamp"]).startswith(target_date)
            ]

        if limit is not None and limit >= 0:
            items = items[:limit]
        return items, total

    def delete_entry(self, entry_id: str) -> bool:
        """Delete a single entry by ID; return True if removed."""
        with self._lock:
            before = len(self._entries)
            self._entries = [item for item in self._entries if item["id"] != entry_id]
            removed = len(self._entries) < before
            if removed:
                self._save()
            return removed

    def clear_entries(self) -> int:
        """Remove all persisted recognition history entries."""
        with self._lock:
            count = len(self._entries)
            self._entries = []
            self._save()
            return count

    def get_analytics_summary(self) -> Dict[str, Any]:
        """Compute genuine frequency, prediction, confidence, and mode analytics."""
        with self._lock:
            entries = list(self._entries)

        mode_counts = Counter(e["mode"] for e in entries)
        pipeline_counts = Counter(e["pipeline"] for e in entries)
        sign_counts: Counter[str] = Counter()
        sign_confs: Dict[str, List[float]] = {}
        date_counts: Counter[str] = Counter()
        confidence_buckets = {
            "<60%": 0,
            "60-75%": 0,
            "75-90%": 0,
            "90-100%": 0,
        }

        for entry in entries:
            sign = entry["sign"]
            sign_counts[sign] += 1
            conf = entry.get("confidence")
            if isinstance(conf, (int, float)):
                sign_confs.setdefault(sign, []).append(float(conf))
                if conf < 0.60:
                    confidence_buckets["<60%"] += 1
                elif conf < 0.75:
                    confidence_buckets["60-75%"] += 1
                elif conf < 0.90:
                    confidence_buckets["75-90%"] += 1
                else:
                    confidence_buckets["90-100%"] += 1
            ts = str(entry["timestamp"])
            if len(ts) >= 10:
                date_counts[ts[:10]] += 1

        prediction_distribution = [
            {
                "sign": sign,
                "count": count,
                "avg_confidence": (
                    round(sum(sign_confs[sign]) / len(sign_confs[sign]), 4)
                    if sign in sign_confs and sign_confs[sign]
                    else None
                ),
            }
            for sign, count in sign_counts.most_common(12)
        ]

        daily_frequency = [
            {"date": day, "count": cnt}
            for day, cnt in sorted(date_counts.items())[-14:]
        ]

        return {
            "total_events": len(entries),
            "static_events": pipeline_counts.get("STATIC", 0),
            "dynamic_events": pipeline_counts.get("DYNAMIC", 0),
            "mode_usage": {
                "AUTO": mode_counts.get("AUTO", 0),
                "STATIC": mode_counts.get("STATIC", 0),
                "DYNAMIC": mode_counts.get("DYNAMIC", 0),
            },
            "prediction_distribution": prediction_distribution,
            "confidence_buckets": [
                {"bucket": k, "count": v} for k, v in confidence_buckets.items()
            ],
            "daily_frequency": daily_frequency,
        }

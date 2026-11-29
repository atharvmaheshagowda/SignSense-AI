"""Session-grouped evaluation for dynamic ASL recordings (prevents session leakage)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.inspect_dynamic_dataset import inspect_dynamic_dataset
from scripts.train_dynamic_model import (
    DEFAULT_MAX_SEQUENCE_LENGTH,
    DEFAULT_RANDOM_SEED,
    build_lstm_model,
    fit_sequence_scaler,
    transform_and_pad_sequences,
)
from src.dynamic_dataset_collector import DEFAULT_DYNAMIC_DATA_DIR
from src.landmark_features import NUM_FEATURES


def analyze_session_coverage(data_dir: Path = DEFAULT_DYNAMIC_DATA_DIR) -> Dict[str, Any]:
    """Analyze how many independent collection sessions exist per label."""
    report = inspect_dynamic_dataset(data_dir=data_dir)
    by_session: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_label: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    records: List[Tuple[str, str, np.ndarray]] = []

    for path in sorted(data_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        label = str(payload.get("label", "")).strip().upper()
        sid = str(payload.get("session_id", "")).strip() or "UNKNOWN_SESSION"
        frames = payload.get("frames")
        if not label or not isinstance(frames, list) or not frames:
            continue
        by_session[sid][label] += 1
        by_label[label][sid] += 1
        records.append((sid, label, np.asarray(frames, dtype=np.float32)))

    all_labels = sorted(by_label.keys())
    all_sessions = sorted(by_session.keys())
    single_session_labels = [lbl for lbl in all_labels if len(by_label[lbl]) < 2]

    # A held-out session split is valid if at least one session can be held out
    # while leaving every class present in the remaining training sessions.
    valid_held_out_sessions = []
    for sid in all_sessions:
        train_labels = {
            lbl for other_sid in all_sessions if other_sid != sid for lbl in by_session[other_sid]
        }
        if set(all_labels).issubset(train_labels):
            valid_held_out_sessions.append(sid)

    sufficient = (
        len(all_sessions) >= 2
        and len(single_session_labels) == 0
        and len(valid_held_out_sessions) > 0
        and report["corrupted_samples"] == 0
    )

    reason = ""
    if not sufficient:
        if len(all_sessions) < 2:
            reason = f"Only {len(all_sessions)} session found; need >= 2 independent sessions."
        elif single_session_labels:
            reason = (
                "Each of these classes appears in only 1 collection session: "
                f"{', '.join(single_session_labels)}. Holding out any session leaves "
                "train or test missing classes."
            )
        else:
            reason = "No held-out session split preserves all classes in the training set."

    return {
        "data_dir": str(data_dir),
        "total_valid_samples": report["total_valid_samples"],
        "sessions": {sid: dict(cnts) for sid, cnts in sorted(by_session.items())},
        "labels_by_session": {lbl: dict(cnts) for lbl, cnts in sorted(by_label.items())},
        "single_session_labels": single_session_labels,
        "valid_held_out_sessions": valid_held_out_sessions,
        "reliable_session_evaluation": sufficient,
        "reason": reason,
        "_records": records,
    }


def evaluate_held_out_session(
    data_dir: Path = DEFAULT_DYNAMIC_DATA_DIR,
    test_session_id: Optional[str] = None,
    epochs: int = 35,
    batch_size: int = 8,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> Dict[str, Any]:
    """Train only on non-test sessions and evaluate on ``test_session_id``."""
    coverage = analyze_session_coverage(data_dir=data_dir)
    if not coverage["reliable_session_evaluation"]:
        return {
            "evaluated": False,
            "reliable_session_evaluation": False,
            "reason": coverage["reason"],
            "sessions": coverage["sessions"],
            "labels_by_session": coverage["labels_by_session"],
        }

    chosen_test_session = test_session_id or coverage["valid_held_out_sessions"][0]
    if chosen_test_session not in coverage["valid_held_out_sessions"]:
        return {
            "evaluated": False,
            "reliable_session_evaluation": False,
            "reason": (
                f"Session '{chosen_test_session}' cannot be held out while keeping "
                "all classes in training."
            ),
            "sessions": coverage["sessions"],
        }

    records: List[Tuple[str, str, np.ndarray]] = coverage["_records"]
    train_seqs = [seq for sid, _, seq in records if sid != chosen_test_session]
    train_labels_str = [lbl for sid, lbl, _ in records if sid != chosen_test_session]
    test_seqs = [seq for sid, _, seq in records if sid == chosen_test_session]
    test_labels_str = [lbl for sid, lbl, _ in records if sid == chosen_test_session]

    class_labels = sorted(set(train_labels_str))
    label_to_idx = {lbl: idx for idx, lbl in enumerate(class_labels)}
    y_train = np.asarray([label_to_idx[lbl] for lbl in train_labels_str], dtype=np.int32)
    y_test = np.asarray([label_to_idx[lbl] for lbl in test_labels_str], dtype=np.int32)

    seq_len = max(DEFAULT_MAX_SEQUENCE_LENGTH, max(len(s) for s in train_seqs + test_seqs))
    mean, scale = fit_sequence_scaler(train_seqs)
    X_train = transform_and_pad_sequences(train_seqs, mean, scale, seq_len)
    X_test = transform_and_pad_sequences(test_seqs, mean, scale, seq_len)

    import tensorflow as tf

    tf.keras.utils.set_random_seed(random_seed)
    model = build_lstm_model(seq_len, NUM_FEATURES, len(class_labels))
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)

    probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_test, y_pred))
    _, _, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=list(range(len(class_labels))), average="macro", zero_division=0
    )

    return {
        "evaluated": True,
        "reliable_session_evaluation": True,
        "test_session_id": chosen_test_session,
        "train_samples": len(train_seqs),
        "test_samples": len(test_seqs),
        "class_labels": class_labels,
        "test_accuracy": acc,
        "macro_f1": float(macro_f1),
        "test_label_counts": dict(Counter(test_labels_str)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Session-based dynamic ASL evaluation.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DYNAMIC_DATA_DIR)
    parser.add_argument("--test-session", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    res = evaluate_held_out_session(data_dir=args.data_dir, test_session_id=args.test_session)
    print(json.dumps(res, indent=2))

"""Preprocess dynamic ASL sequences, train a Keras LSTM model, evaluate, and export."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.inspect_dynamic_dataset import inspect_dynamic_dataset
from src.dynamic_dataset_collector import DEFAULT_DYNAMIC_DATA_DIR
from src.landmark_features import NUM_FEATURES

DEFAULT_DYNAMIC_MODEL_OUT = PROJECT_ROOT / "models" / "dynamic_sign_model.keras"
DEFAULT_DYNAMIC_META_OUT = PROJECT_ROOT / "models" / "dynamic_sign_metadata.json"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_RANDOM_SEED = 42
DEFAULT_MAX_SEQUENCE_LENGTH = 45
DEFAULT_MIN_SEQUENCE_LENGTH = 12
MASK_VALUE = 0.0


class DynamicTrainingError(RuntimeError):
    """Raised when dataset validation or dynamic model training fails."""


def load_validated_sequences(
    data_dir: Path = DEFAULT_DYNAMIC_DATA_DIR,
    min_samples_per_class: int = 5,
) -> Tuple[List[np.ndarray], np.ndarray, List[str], Dict[str, Any]]:
    """Validate and load complete recording sequences from JSON files."""
    report = inspect_dynamic_dataset(data_dir=data_dir, expected_features=NUM_FEATURES)
    if report["corrupted_samples"] > 0:
        raise DynamicTrainingError(
            f"Found {report['corrupted_samples']} corrupted dynamic samples. "
            "Run scripts/inspect_dynamic_dataset.py to inspect and fix them before training."
        )
    if report["duplicate_sample_ids"]:
        raise DynamicTrainingError(
            f"Found duplicate sample_ids: {report['duplicate_sample_ids']}."
        )

    counts: Dict[str, int] = report["counts_per_label"]
    if len(counts) < 2:
        raise DynamicTrainingError(
            f"Need at least 2 dynamic classes to train a classifier, found {len(counts)}."
        )

    too_few = {lbl: c for lbl, c in counts.items() if c < min_samples_per_class}
    if too_few:
        raise DynamicTrainingError(
            f"Classes have fewer than {min_samples_per_class} samples: {too_few}."
        )

    class_labels = sorted(counts.keys())
    sequences: List[np.ndarray] = []
    labels: List[str] = []
    session_ids: set[str] = set()

    for path in sorted(data_dir.rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        label = str(payload["label"]).strip().upper()
        frames = np.asarray(payload["frames"], dtype=np.float32)
        sequences.append(frames)
        labels.append(label)
        sid = payload.get("session_id")
        if sid:
            session_ids.add(str(sid))

    report["unique_session_ids"] = sorted(session_ids)
    return sequences, np.asarray(labels, dtype=str), class_labels, report


def split_sequences(
    sequences: Sequence[np.ndarray],
    labels: np.ndarray,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> Tuple[
    List[np.ndarray],
    List[np.ndarray],
    List[np.ndarray],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Split complete recordings into 70% train / 15% validation / 15% test."""
    indices = np.arange(len(sequences))
    train_idx, temp_idx, y_train, y_temp = train_test_split(
        indices,
        labels,
        test_size=0.30,
        stratify=labels,
        random_state=random_seed,
    )
    val_idx, test_idx, y_val, y_test = train_test_split(
        temp_idx,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_seed,
    )

    X_train = [sequences[i] for i in train_idx]
    X_val = [sequences[i] for i in val_idx]
    X_test = [sequences[i] for i in test_idx]
    return X_train, X_val, X_test, y_train, y_val, y_test


def fit_sequence_scaler(train_sequences: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean and std from training sequences only."""
    stacked = np.concatenate(train_sequences, axis=0).astype(np.float64)
    mean = np.mean(stacked, axis=0)
    scale = np.std(stacked, axis=0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return mean.astype(np.float32), scale.astype(np.float32)


def transform_and_pad_sequences(
    sequences: Sequence[np.ndarray],
    mean: np.ndarray,
    scale: np.ndarray,
    max_sequence_length: int,
    mask_value: float = MASK_VALUE,
) -> np.ndarray:
    """Scale real frames using training stats, then post-pad with mask_value."""
    num_samples = len(sequences)
    out = np.full(
        (num_samples, max_sequence_length, NUM_FEATURES),
        fill_value=mask_value,
        dtype=np.float32,
    )
    for idx, seq in enumerate(sequences):
        scaled = (seq.astype(np.float32) - mean) / scale
        # Keep the most recent frames if a sequence exceeds max_sequence_length
        clipped = scaled[-max_sequence_length:]
        out[idx, : len(clipped), :] = clipped
    return out


def build_lstm_model(
    sequence_length: int,
    num_features: int,
    num_classes: int,
    mask_value: float = MASK_VALUE,
) -> Any:
    """Build a lightweight TensorFlow/Keras LSTM classifier for CPU inference."""
    import tensorflow as tf
    from tensorflow import keras

    tf.keras.utils.set_random_seed(DEFAULT_RANDOM_SEED)

    inputs = keras.Input(shape=(sequence_length, num_features), name="landmark_sequence")
    x = keras.layers.Masking(mask_value=mask_value, name="sequence_mask")(inputs)
    x = keras.layers.LSTM(64, return_sequences=True, name="lstm_1")(x)
    x = keras.layers.Dropout(0.3, name="dropout_1")(x)
    x = keras.layers.LSTM(32, name="lstm_2")(x)
    x = keras.layers.Dropout(0.3, name="dropout_2")(x)
    x = keras.layers.Dense(32, activation="relu", name="dense_hidden")(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="class_probs")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="dynamic_sign_lstm")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _save_training_curves(history: Dict[str, List[float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    epochs = range(1, len(history["loss"]) + 1)
    ax1.plot(epochs, history["loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"], label="Val Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Sparse Categorical Crossentropy")
    ax1.legend()

    ax2.plot(epochs, history["accuracy"], label="Train Accuracy")
    ax2.plot(epochs, history["val_accuracy"], label="Val Accuracy")
    ax2.set_title("Training & Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _save_confusion_matrix(
    cm: np.ndarray,
    labels: Sequence[str],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title="Dynamic Held-Out Test Confusion Matrix",
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(int(cm[i, j])),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_dynamic_model(
    data_dir: Path = DEFAULT_DYNAMIC_DATA_DIR,
    model_output_path: Path = DEFAULT_DYNAMIC_MODEL_OUT,
    metadata_output_path: Path = DEFAULT_DYNAMIC_META_OUT,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    epochs: int = 80,
    batch_size: int = 8,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> Dict[str, Any]:
    """Validate dataset, train LSTM, evaluate on test set, and export artifacts."""
    import tensorflow as tf
    from tensorflow import keras

    tf.keras.utils.set_random_seed(random_seed)

    sequences, labels, class_labels, data_report = load_validated_sequences(data_dir=data_dir)
    observed_max = max(len(seq) for seq in sequences)
    seq_len = max(max_sequence_length, observed_max)

    X_train_raw, X_val_raw, X_test_raw, y_train_str, y_val_str, y_test_str = split_sequences(
        sequences, labels, random_seed=random_seed
    )

    label_to_idx = {lbl: idx for idx, lbl in enumerate(class_labels)}
    y_train = np.asarray([label_to_idx[lbl] for lbl in y_train_str], dtype=np.int32)
    y_val = np.asarray([label_to_idx[lbl] for lbl in y_val_str], dtype=np.int32)
    y_test = np.asarray([label_to_idx[lbl] for lbl in y_test_str], dtype=np.int32)

    mean, scale = fit_sequence_scaler(X_train_raw)
    X_train = transform_and_pad_sequences(X_train_raw, mean, scale, seq_len)
    X_val = transform_and_pad_sequences(X_val_raw, mean, scale, seq_len)
    X_test = transform_and_pad_sequences(X_test_raw, mean, scale, seq_len)

    model = build_lstm_model(
        sequence_length=seq_len,
        num_features=NUM_FEATURES,
        num_classes=len(class_labels),
    )

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_output_path),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    history_obj = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # Load best checkpoint saved by ModelCheckpoint
    best_model = keras.models.load_model(model_output_path)

    test_probs = best_model.predict(X_test, verbose=0)
    y_pred = np.argmax(test_probs, axis=1)

    test_acc = float(accuracy_score(y_test, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=list(range(len(class_labels))), average="macro", zero_division=0
    )
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(class_labels))),
        target_names=class_labels,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(class_labels))),
        target_names=class_labels,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_labels))))

    per_class_metrics = {
        cls: {
            "precision": float(report_dict[cls]["precision"]),
            "recall": float(report_dict[cls]["recall"]),
            "f1": float(report_dict[cls]["f1-score"]),
            "support": int(report_dict[cls]["support"]),
        }
        for cls in class_labels
        if cls in report_dict
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    curves_path = reports_dir / "dynamic_training_curves.png"
    cm_path = reports_dir / "dynamic_confusion_matrix.png"
    report_txt_path = reports_dir / "dynamic_evaluation_report.txt"

    history_clean = {k: [float(v) for v in vals] for k, vals in history_obj.history.items()}
    _save_training_curves(history_clean, curves_path)
    _save_confusion_matrix(cm, class_labels, cm_path)

    best_epoch = int(np.argmin(history_clean["val_loss"])) + 1
    with report_txt_path.open("w", encoding="utf-8") as handle:
        handle.write(f"Dynamic Model: Keras LSTM\n")
        handle.write(f"Classes: {class_labels}\n")
        handle.write(
            f"Split Sizes: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}\n"
        )
        handle.write(f"Best Epoch (val_loss): {best_epoch}/{len(history_clean['loss'])}\n")
        handle.write(f"Best Val Loss: {min(history_clean['val_loss']):.4f}\n")
        handle.write(
            f"Test Accuracy: {test_acc:.4f}, Macro F1: {macro_f1:.4f}, "
            f"Macro Precision: {macro_p:.4f}, Macro Recall: {macro_r:.4f}\n\n"
        )
        handle.write(report_text)

    arch_summary = [
        {"name": layer.name, "type": layer.__class__.__name__}
        for layer in best_model.layers
    ]

    metadata: Dict[str, Any] = {
        "model_type": "Keras LSTM",
        "class_labels": class_labels,
        "input_feature_count": NUM_FEATURES,
        "sequence_length": {
            "max_sequence_length": seq_len,
            "min_sequence_length": DEFAULT_MIN_SEQUENCE_LENGTH,
            "padding": "post",
            "mask_value": MASK_VALUE,
        },
        "scaling": {
            "type": "standard_scaler",
            "mean": [float(v) for v in mean],
            "scale": [float(v) for v in scale],
        },
        "model_architecture": {
            "layers": arch_summary,
            "total_params": int(best_model.count_params()),
        },
        "dataset_counts": {
            "total_valid_samples": int(data_report["total_valid_samples"]),
            "per_class": data_report["counts_per_label"],
            "sequence_length_stats": data_report["sequence_length_stats"],
            "unique_session_ids": data_report.get("unique_session_ids", []),
        },
        "split_counts": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "evaluation_metrics": {
            "best_epoch": best_epoch,
            "best_val_loss": float(min(history_clean["val_loss"])),
            "test_accuracy": test_acc,
            "macro_precision": float(macro_p),
            "macro_recall": float(macro_r),
            "macro_f1": float(macro_f1),
            "per_class": per_class_metrics,
            "confusion_matrix": cm.tolist(),
        },
        "training_timestamp": datetime.now(timezone.utc).isoformat(),
        "random_seed": random_seed,
    }

    metadata_output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "metadata": metadata,
        "history": history_clean,
        "classification_report": report_text,
        "curves_path": str(curves_path),
        "confusion_matrix_path": str(cm_path),
        "report_path": str(report_txt_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train dynamic ASL LSTM classifier.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DYNAMIC_DATA_DIR)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_DYNAMIC_MODEL_OUT)
    parser.add_argument("--metadata-out", type=Path, default=DEFAULT_DYNAMIC_META_OUT)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--max-len", type=int, default=DEFAULT_MAX_SEQUENCE_LENGTH)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        res = train_dynamic_model(
            data_dir=args.data_dir,
            model_output_path=args.model_out,
            metadata_output_path=args.metadata_out,
            reports_dir=args.reports_dir,
            max_sequence_length=args.max_len,
            epochs=args.epochs,
            batch_size=args.batch_size,
            random_seed=args.seed,
        )
    except DynamicTrainingError as exc:
        print(f"Training aborted: {exc}", file=sys.stderr)
        sys.exit(1)

    metrics = res["metadata"]["evaluation_metrics"]
    print(f"Best epoch: {metrics['best_epoch']} (val_loss={metrics['best_val_loss']:.4f})")
    print(f"Test Accuracy: {metrics['test_accuracy']:.4f}, Macro F1: {metrics['macro_f1']:.4f}")
    print("\nClassification Report:")
    print(res["classification_report"])

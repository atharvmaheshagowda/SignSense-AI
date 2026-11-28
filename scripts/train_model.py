"""Train, compare, evaluate, and export a local ASL static sign classifier."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_collector import CSV_HEADER, DEFAULT_DATASET_PATH
from src.landmark_features import ASL_STATIC_CLASSES, NUM_FEATURES

DEFAULT_MODEL_OUTPUT = PROJECT_ROOT / "models" / "sign_classifier.joblib"
DEFAULT_METADATA_OUTPUT = PROJECT_ROOT / "models" / "model_metadata.json"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_RANDOM_SEED = 42
DATA_LEAKAGE_NOTE = (
    "Dataset CSV has no session or recording identifier column; stratified random "
    "splitting (70/15/15) was used. Random splitting does not fully eliminate "
    "near-duplicate frame leakage across consecutive webcam captures."
)


class DatasetValidationError(ValueError):
    """Raised when the training dataset fails integrity or schema checks."""


def load_and_validate_dataset(
    csv_path: Path = DEFAULT_DATASET_PATH,
    expected_classes: Sequence[str] = ASL_STATIC_CLASSES,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load and validate the landmark CSV without silently dropping rows.

    Returns:
        ``(X, y, validation_summary)``
    """
    if not csv_path.exists():
        raise DatasetValidationError(f"Dataset file not found: {csv_path}")

    features_list: List[List[float]] = []
    labels_list: List[str] = []
    seen_rows: Counter[Tuple[str, ...]] = Counter()
    invalid_rows: List[int] = []
    unexpected_labels: Counter[str] = Counter()
    expected_set = set(expected_classes)

    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != CSV_HEADER:
            raise DatasetValidationError(
                f"Invalid CSV header: expected {len(CSV_HEADER)} columns "
                f"(label,f0..f{NUM_FEATURES - 1}), got {0 if header is None else len(header)}."
            )

        for row_num, row in enumerate(reader, start=2):
            seen_rows[tuple(row)] += 1
            if len(row) != len(CSV_HEADER):
                invalid_rows.append(row_num)
                continue

            label = row[0].strip().upper()
            if not label:
                invalid_rows.append(row_num)
                continue
            if label not in expected_set:
                unexpected_labels[label] += 1

            parsed_row: List[float] = []
            row_valid = True
            for val in row[1:]:
                if val == "":
                    row_valid = False
                    break
                try:
                    num = float(val)
                except ValueError:
                    row_valid = False
                    break
                if not math.isfinite(num):
                    row_valid = False
                    break
                parsed_row.append(num)

            if not row_valid:
                invalid_rows.append(row_num)
                continue

            labels_list.append(label)
            features_list.append(parsed_row)

    duplicate_rows = sum(c - 1 for c in seen_rows.values() if c > 1)
    class_counts = dict(Counter(labels_list))
    missing_classes = [cls for cls in expected_classes if class_counts.get(cls, 0) == 0]

    summary: Dict[str, Any] = {
        "csv_path": str(csv_path),
        "total_samples": len(labels_list),
        "feature_count": NUM_FEATURES,
        "class_counts": {cls: class_counts.get(cls, 0) for cls in expected_classes},
        "missing_classes": missing_classes,
        "unexpected_labels": dict(unexpected_labels),
        "invalid_rows": invalid_rows,
        "duplicate_rows": duplicate_rows,
        "has_session_id": False,
    }

    if invalid_rows:
        raise DatasetValidationError(
            f"Found {len(invalid_rows)} missing/invalid rows (first few: {invalid_rows[:5]})."
        )
    if unexpected_labels:
        raise DatasetValidationError(
            f"Found unsupported class labels: {dict(unexpected_labels)}."
        )
    if missing_classes:
        raise DatasetValidationError(
            f"Missing required classes: {', '.join(missing_classes)}."
        )

    X = np.asarray(features_list, dtype=np.float64)
    y = np.asarray(labels_list, dtype=str)
    return X, y, summary


def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Perform stratified 70% train / 15% validation / 15% test split."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=random_seed,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_seed,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[str],
) -> Dict[str, Any]:
    """Compute overall, macro, per-class metrics, and confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(labels),
        average="macro",
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(labels),
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(labels),
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))

    per_class = {
        cls: {
            "precision": float(report_dict[cls]["precision"]),
            "recall": float(report_dict[cls]["recall"]),
            "f1": float(report_dict[cls]["f1-score"]),
            "support": int(report_dict[cls]["support"]),
        }
        for cls in labels
        if cls in report_dict
    }

    return {
        "accuracy": acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
        "classification_report_text": report_text,
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: Sequence[str],
    output_path: Path,
    title: str,
) -> None:
    """Render and save a confusion matrix PNG image."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def build_candidate_models(random_seed: int = DEFAULT_RANDOM_SEED) -> Dict[str, Any]:
    """Create the candidate classifiers to train and compare."""
    return {
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200,
            random_state=random_seed,
            n_jobs=-1,
        ),
        "SVC (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svc",
                    SVC(
                        kernel="rbf",
                        C=10.0,
                        gamma="scale",
                        probability=True,
                        random_state=random_seed,
                    ),
                ),
            ]
        ),
    }


def train_and_evaluate(
    csv_path: Path = DEFAULT_DATASET_PATH,
    model_output_path: Path = DEFAULT_MODEL_OUTPUT,
    metadata_output_path: Path = DEFAULT_METADATA_OUTPUT,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    random_seed: int = DEFAULT_RANDOM_SEED,
    expected_classes: Sequence[str] = ASL_STATIC_CLASSES,
) -> Dict[str, Any]:
    """Run validation, splitting, model comparison, test evaluation, and export."""
    X, y, data_summary = load_and_validate_dataset(
        csv_path=csv_path,
        expected_classes=expected_classes,
    )
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        X, y, random_seed=random_seed
    )

    labels = list(expected_classes)
    candidates = build_candidate_models(random_seed=random_seed)
    val_results: Dict[str, Dict[str, Any]] = {}
    trained_models: Dict[str, Any] = {}

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        val_pred = model.predict(X_val)
        metrics = compute_metrics(y_val, val_pred, labels=labels)
        val_results[name] = {
            "accuracy": metrics["accuracy"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
        }
        trained_models[name] = model

    # Select solely based on validation performance (macro F1, then accuracy).
    selected_name = max(
        val_results.keys(),
        key=lambda k: (val_results[k]["macro_f1"], val_results[k]["accuracy"]),
    )
    selected_model = trained_models[selected_name]

    # Evaluate selected model exactly once on the held-out test set.
    test_pred = selected_model.predict(X_test)
    test_metrics = compute_metrics(y_test, test_pred, labels=labels)

    # Save model artifact
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, model_output_path)

    # Save reports
    reports_dir.mkdir(parents=True, exist_ok=True)
    cm_path = reports_dir / "confusion_matrix.png"
    save_confusion_matrix_plot(
        np.asarray(test_metrics["confusion_matrix"]),
        labels=labels,
        output_path=cm_path,
        title=f"Held-Out Test Confusion Matrix ({selected_name})",
    )

    report_txt_path = reports_dir / "evaluation_report.txt"
    with report_txt_path.open("w", encoding="utf-8") as handle:
        handle.write(f"Selected Model: {selected_name}\n")
        handle.write(f"Random Seed: {random_seed}\n")
        handle.write(f"Dataset Size: {data_summary['total_samples']}\n")
        handle.write(
            f"Split Sizes: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}\n"
        )
        handle.write(f"Data Leakage Note: {DATA_LEAKAGE_NOTE}\n\n")
        handle.write("Validation Metrics:\n")
        for name, m in val_results.items():
            handle.write(
                f"  - {name}: accuracy={m['accuracy']:.4f}, macro_f1={m['macro_f1']:.4f}, "
                f"macro_precision={m['macro_precision']:.4f}, macro_recall={m['macro_recall']:.4f}\n"
            )
        handle.write("\nHeld-Out Test Metrics:\n")
        handle.write(
            f"  accuracy={test_metrics['accuracy']:.4f}, "
            f"macro_f1={test_metrics['macro_f1']:.4f}, "
            f"macro_precision={test_metrics['macro_precision']:.4f}, "
            f"macro_recall={test_metrics['macro_recall']:.4f}\n\n"
        )
        handle.write("Held-Out Test Classification Report:\n")
        handle.write(test_metrics["classification_report_text"])

    metadata: Dict[str, Any] = {
        "selected_model_type": selected_name,
        "supported_labels": labels,
        "feature_count": NUM_FEATURES,
        "dataset_size": data_summary["total_samples"],
        "split_sizes": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "training_date": datetime.now(timezone.utc).isoformat(),
        "random_seed": random_seed,
        "data_leakage_note": DATA_LEAKAGE_NOTE,
        "validation_metrics": val_results,
        "test_metrics": {
            "accuracy": test_metrics["accuracy"],
            "macro_precision": test_metrics["macro_precision"],
            "macro_recall": test_metrics["macro_recall"],
            "macro_f1": test_metrics["macro_f1"],
            "per_class": test_metrics["per_class"],
            "confusion_matrix": test_metrics["confusion_matrix"],
        },
        "artifacts": {
            "model_path": str(model_output_path),
            "confusion_matrix_png": str(cm_path),
            "evaluation_report_txt": str(report_txt_path),
        },
    }

    metadata_output_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_output_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    metrics_json_path = reports_dir / "evaluation_metrics.json"
    with metrics_json_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return {
        "data_summary": data_summary,
        "selected_model": selected_name,
        "validation_metrics": val_results,
        "test_metrics": test_metrics,
        "metadata": metadata,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate ASL sign classifier.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_OUTPUT)
    parser.add_argument("--metadata-out", type=Path, default=DEFAULT_METADATA_OUTPUT)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        result = train_and_evaluate(
            csv_path=args.csv,
            model_output_path=args.model_out,
            metadata_output_path=args.metadata_out,
            reports_dir=args.reports_dir,
            random_seed=args.seed,
        )
    except DatasetValidationError as exc:
        print(f"Dataset validation failed: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Dataset size: {result['data_summary']['total_samples']} samples")
    print(f"Duplicate rows: {result['data_summary']['duplicate_rows']}")
    print("Validation comparison:")
    for name, m in result["validation_metrics"].items():
        print(f"  {name}: acc={m['accuracy']:.4f}, macro_f1={m['macro_f1']:.4f}")
    print(f"Selected model: {result['selected_model']}")
    tm = result["test_metrics"]
    print(f"Held-out test: acc={tm['accuracy']:.4f}, macro_f1={tm['macro_f1']:.4f}")
    print(f"Saved model: {args.model_out}")
    print(f"Saved metadata: {args.metadata_out}")
    print(f"Saved reports in: {args.reports_dir}")

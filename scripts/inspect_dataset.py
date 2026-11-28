"""Inspect the collected ASL landmark CSV dataset for quality and balance."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import sys
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_collector import CSV_HEADER, DEFAULT_DATASET_PATH, TARGET_SAMPLES_PER_CLASS
from src.landmark_features import ASL_STATIC_CLASSES


def inspect_dataset(
    csv_path: Path = DEFAULT_DATASET_PATH,
    target_per_class: int = TARGET_SAMPLES_PER_CLASS,
) -> Dict[str, object]:
    """Analyze the CSV dataset without modifying or deleting any rows."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    counts: Counter[str] = Counter()
    seen_rows: Counter[tuple[str, ...]] = Counter()
    invalid_rows: List[int] = []
    total_rows = 0

    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != CSV_HEADER:
            raise ValueError(
                f"Invalid CSV header: expected {len(CSV_HEADER)} columns (label,f0..f62), "
                f"got {0 if header is None else len(header)}."
            )

        for row_num, row in enumerate(reader, start=2):
            total_rows += 1
            seen_rows[tuple(row)] += 1

            if len(row) != len(CSV_HEADER):
                invalid_rows.append(row_num)
                continue

            label = row[0].strip().upper()
            if not label:
                invalid_rows.append(row_num)
                continue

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

            if not row_valid:
                invalid_rows.append(row_num)
            else:
                counts[label] += 1

    duplicate_rows = sum(c - 1 for c in seen_rows.values() if c > 1)
    under_target = [cls for cls in ASL_STATIC_CLASSES if counts.get(cls, 0) < target_per_class]

    class_counts_all = [counts.get(cls, 0) for cls in ASL_STATIC_CLASSES]
    is_balanced = (
        len(set(class_counts_all)) == 1
        and class_counts_all[0] > 0
        and len(invalid_rows) == 0
    )

    return {
        "csv_path": str(csv_path),
        "total_samples": total_rows,
        "valid_samples": sum(counts.values()),
        "counts": dict(counts),
        "invalid_rows": invalid_rows,
        "duplicate_rows": duplicate_rows,
        "under_target_classes": under_target,
        "is_balanced": is_balanced,
    }


def print_report(report: Dict[str, object], target_per_class: int) -> None:
    """Print a human-readable dataset quality report."""
    print(f"Dataset Path: {report['csv_path']}")
    print(f"Total Rows: {report['total_samples']}")
    print(f"Valid Samples: {report['valid_samples']}")
    print(f"Missing/Invalid Rows: {len(report['invalid_rows'])}")
    print(f"Duplicate Rows: {report['duplicate_rows']}")
    print(f"Balanced (all 24 classes equal & > 0): {report['is_balanced']}")
    print("\nSamples per class:")

    counts: Dict[str, int] = report["counts"]  # type: ignore[assignment]
    for cls in ASL_STATIC_CLASSES:
        print(f"  {cls}: {counts.get(cls, 0)}")

    unexpected = sorted(set(counts.keys()) - set(ASL_STATIC_CLASSES))
    if unexpected:
        print("\nUnexpected classes:")
        for cls in unexpected:
            print(f"  {cls}: {counts[cls]}")

    under_target: List[str] = report["under_target_classes"]  # type: ignore[assignment]
    print(f"\nClasses with fewer than {target_per_class} samples ({len(under_target)}):")
    print("  " + (", ".join(under_target) if under_target else "None"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect ASL landmark CSV dataset.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to CSV dataset (default: data/raw/landmarks.csv).",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=TARGET_SAMPLES_PER_CLASS,
        help="Target samples per class (default: 250).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        result = inspect_dataset(csv_path=args.csv, target_per_class=args.target)
        print_report(result, target_per_class=args.target)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Inspection error: {exc}", file=sys.stderr)
        sys.exit(1)

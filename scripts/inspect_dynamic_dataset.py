"""Inspect and validate the collected dynamic sign JSON dataset."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dynamic_dataset_collector import DEFAULT_DYNAMIC_DATA_DIR
from src.landmark_features import NUM_FEATURES


def inspect_dynamic_dataset(
    data_dir: Path = DEFAULT_DYNAMIC_DATA_DIR,
    expected_features: int = NUM_FEATURES,
) -> Dict[str, Any]:
    """Inspect all JSON samples under ``data_dir`` and report any corruption or imbalance."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dynamic dataset directory not found: {data_dir}")

    json_files = sorted(data_dir.rglob("*.json"))
    valid_samples: List[Dict[str, Any]] = []
    counts: Counter[str] = Counter()
    seq_lengths: List[int] = []
    sample_id_counts: Counter[str] = Counter()

    invalid_json_files: List[str] = []
    malformed_frames_files: List[Tuple[str, str]] = []
    wrong_dim_files: List[Tuple[str, str]] = []
    non_finite_files: List[str] = []
    label_mismatch_files: List[Tuple[str, str]] = []

    for path in json_files:
        rel_path = str(path.relative_to(data_dir))
        try:
            raw_text = path.read_text(encoding="utf-8")
            payload = json.loads(raw_text)
        except (OSError, json.JSONDecodeError) as exc:
            invalid_json_files.append(f"{rel_path}: {exc}")
            continue

        if not isinstance(payload, dict):
            invalid_json_files.append(f"{rel_path}: root JSON value is not an object")
            continue

        sample_id = str(payload.get("sample_id", "")).strip()
        if sample_id:
            sample_id_counts[sample_id] += 1

        label = str(payload.get("label", "")).strip().upper()
        parent_label = path.parent.name.strip().upper()
        if not label:
            malformed_frames_files.append((rel_path, "missing label"))
            continue
        if label != parent_label:
            label_mismatch_files.append((rel_path, f"json label={label!r} vs folder={parent_label!r}"))

        frames = payload.get("frames")
        if not isinstance(frames, list) or len(frames) == 0:
            malformed_frames_files.append((rel_path, "frames missing or empty"))
            continue

        declared_len = payload.get("sequence_length")
        if declared_len is not None and declared_len != len(frames):
            malformed_frames_files.append(
                (rel_path, f"sequence_length={declared_len} != len(frames)={len(frames)}")
            )
            continue

        has_malformed = False
        has_wrong_dim = False
        has_non_finite = False

        for frame_idx, frame in enumerate(frames):
            if not isinstance(frame, list):
                malformed_frames_files.append((rel_path, f"frame {frame_idx} is not a list"))
                has_malformed = True
                break
            if len(frame) != expected_features:
                wrong_dim_files.append(
                    (rel_path, f"frame {frame_idx} has {len(frame)} features, expected {expected_features}")
                )
                has_wrong_dim = True
                break
            for val in frame:
                if not isinstance(val, (int, float)) or isinstance(val, bool):
                    malformed_frames_files.append(
                        (rel_path, f"frame {frame_idx} contains non-numeric value {val!r}")
                    )
                    has_malformed = True
                    break
                if not math.isfinite(float(val)):
                    non_finite_files.append(f"{rel_path} (frame {frame_idx})")
                    has_non_finite = True
                    break
            if has_malformed or has_non_finite:
                break

        if has_malformed or has_wrong_dim or has_non_finite:
            continue

        valid_samples.append(payload)
        counts[label] += 1
        seq_lengths.append(len(frames))

    duplicate_sample_ids = {
        sid: cnt for sid, cnt in sample_id_counts.items() if cnt > 1
    }

    if seq_lengths:
        length_stats = {
            "min": min(seq_lengths),
            "max": max(seq_lengths),
            "mean": float(statistics.mean(seq_lengths)),
            "median": float(statistics.median(seq_lengths)),
        }
    else:
        length_stats = {"min": 0, "max": 0, "mean": 0.0, "median": 0.0}

    imbalance_ratio = None
    is_severely_imbalanced = False
    if counts:
        min_c = min(counts.values())
        max_c = max(counts.values())
        imbalance_ratio = (max_c / min_c) if min_c > 0 else float("inf")
        is_severely_imbalanced = imbalance_ratio >= 2.0

    corrupted_count = (
        len(invalid_json_files)
        + len(malformed_frames_files)
        + len(wrong_dim_files)
        + len(non_finite_files)
    )

    return {
        "data_dir": str(data_dir),
        "total_files": len(json_files),
        "total_valid_samples": len(valid_samples),
        "corrupted_samples": corrupted_count,
        "counts_per_label": dict(sorted(counts.items())),
        "sequence_length_stats": length_stats,
        "invalid_json_files": invalid_json_files,
        "malformed_frames_files": malformed_frames_files,
        "wrong_dim_files": wrong_dim_files,
        "non_finite_files": non_finite_files,
        "label_mismatch_files": label_mismatch_files,
        "duplicate_sample_ids": duplicate_sample_ids,
        "imbalance_ratio": imbalance_ratio,
        "is_severely_imbalanced": is_severely_imbalanced,
    }


def print_report(report: Dict[str, Any]) -> None:
    """Print a detailed human-readable inspection report."""
    print(f"Dynamic Dataset Directory: {report['data_dir']}")
    print(f"Total JSON Files Found: {report['total_files']}")
    print(f"Total Valid Samples: {report['total_valid_samples']}")
    print(f"Corrupted/Rejected Samples: {report['corrupted_samples']}")

    print("\nSample Count per Label:")
    counts: Dict[str, int] = report["counts_per_label"]
    if not counts:
        print("  (none)")
    else:
        for label, count in counts.items():
            print(f"  {label}: {count}")

    stats = report["sequence_length_stats"]
    print("\nSequence Length Statistics:")
    print(
        f"  min={stats['min']}, max={stats['max']}, "
        f"mean={stats['mean']:.2f}, median={stats['median']:.2f}"
    )

    print("\nIntegrity Checks:")
    print(f"  Invalid JSON files: {len(report['invalid_json_files'])}")
    for item in report["invalid_json_files"]:
        print(f"    - {item}")
    print(f"  Missing/malformed frames: {len(report['malformed_frames_files'])}")
    for path, reason in report["malformed_frames_files"]:
        print(f"    - {path}: {reason}")
    print(f"  Incorrect feature dimensions: {len(report['wrong_dim_files'])}")
    for path, reason in report["wrong_dim_files"]:
        print(f"    - {path}: {reason}")
    print(f"  NaN or infinite values: {len(report['non_finite_files'])}")
    for item in report["non_finite_files"]:
        print(f"    - {item}")
    print(f"  Label/folder mismatches: {len(report['label_mismatch_files'])}")
    for path, reason in report["label_mismatch_files"]:
        print(f"    - {path}: {reason}")
    print(f"  Duplicate sample IDs: {len(report['duplicate_sample_ids'])}")
    for sid, cnt in report["duplicate_sample_ids"].items():
        print(f"    - {sid}: {cnt} occurrences")

    ratio = report["imbalance_ratio"]
    ratio_str = f"{ratio:.2f}x" if ratio is not None else "N/A"
    print(
        f"\nClass Imbalance Ratio (max/min): {ratio_str} "
        f"(severely imbalanced: {report['is_severely_imbalanced']})"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect dynamic ASL JSON dataset.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_DYNAMIC_DATA_DIR,
        help="Path to dynamic dataset directory (default: data/dynamic/raw).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        rep = inspect_dynamic_dataset(data_dir=args.dir)
    except FileNotFoundError as exc:
        print(f"Inspection error: {exc}", file=sys.stderr)
        sys.exit(1)
    print_report(rep)

#!/usr/bin/env python3
"""Dataset integrity and split-overlap audit for the IDS revision.

This script is intentionally read-only with respect to the original pipeline.
It reproduces the legacy deterministic cleaning and stratified split logic, then
quantifies duplicate structure and exact cross-split feature overlap before any
fitted preprocessing.

Outputs
-------
- dataset_file_manifest.csv
- dataset_integrity_summary.csv
- class_counts_before_after_cleaning.csv
- feature_conflict_summary.csv
- candidate_group_time_columns.csv
- split_overlap_audit.csv
- audit_metadata.json

The audit uses two independent 64-bit pandas row hashes (128 bits total) for
scalable row fingerprinting. Any non-zero conflicting-label result should be
followed by exact row verification before publication claims are finalized.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEEDS = [42, 123, 2024, 3407, 7777]
TASKS = ["binary", "multiclass"]

KNOWN_LABEL_COLUMNS = {
    "Label", "label", "target", "Attack_label", "Attack_type",
    "class1", "class2", "class3",
}

DATASET_SPECS = {
    "CICIDS": {
        "filename": "CICIDS.csv",
        "label_column": "Label",
        "normal_labels": [1],
    },
    "Edge": {
        "filename": "Edge_Dataset.csv",
        "label_column": "Attack_type",
        "normal_labels": ["Normal"],
    },
    "MQTT": {
        "filename": "MQTT_IOT_IDS2020.csv",
        "label_column": "target",
        "normal_labels": ["Benign"],
    },
    "X_IIOTID": {
        "filename": "X-IIOTID dataset.csv",
        "label_column": "class1",
        "normal_labels": ["Normal"],
    },
}

HASH_KEY_1 = "idsauditkey00001"
HASH_KEY_2 = "idsauditkey00002"

GROUP_TIME_PATTERN = re.compile(
    r"(?:^|[._\- ])(date|time|timestamp|session|device|host|src|scr|dst|des|ip|port|flow|capture|scenario|user|client|server|broker)(?:$|[._\- ])",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class FileManifestRow:
    dataset: str
    filename: str
    path: str
    size_bytes: int
    sha256: str
    rows: int
    columns: int
    label_column: str


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def normalize_label(value: object) -> str:
    return str(value).strip().lower()


def make_binary_labels(y: pd.Series, normal_values: Iterable[object]) -> pd.Series:
    normal_set = {normalize_label(v) for v in normal_values}
    return y.astype(str).map(lambda v: 0 if normalize_label(v) in normal_set else 1)


def clean_like_legacy(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    cleaned = df.drop_duplicates().copy()
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    cleaned = cleaned.dropna(axis=1, how="all")
    if label_col not in cleaned.columns:
        raise ValueError(f"Label column missing after cleaning: {label_col}")
    return cleaned


def model_feature_columns(df: pd.DataFrame, active_label_col: str) -> list[str]:
    return [
        c for c in df.columns
        if c != active_label_col and c not in KNOWN_LABEL_COLUMNS
    ]


def double_row_hash(frame: pd.DataFrame) -> pd.DataFrame:
    """Return two independent uint64 row hashes for a DataFrame."""
    h1 = pd.util.hash_pandas_object(
        frame, index=False, categorize=True, hash_key=HASH_KEY_1
    ).to_numpy(dtype=np.uint64, copy=False)
    h2 = pd.util.hash_pandas_object(
        frame, index=False, categorize=True, hash_key=HASH_KEY_2
    ).to_numpy(dtype=np.uint64, copy=False)
    return pd.DataFrame({"h1": h1, "h2": h2})


def pair_set(hash_df: pd.DataFrame) -> set[tuple[int, int]]:
    return set(zip(hash_df["h1"].tolist(), hash_df["h2"].tolist()))


def exact_overlap_counts(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, int]:
    a_set = pair_set(a)
    b_set = pair_set(b)
    common = a_set.intersection(b_set)
    return {
        "unique_fingerprints_a": len(a_set),
        "unique_fingerprints_b": len(b_set),
        "shared_unique_fingerprints": len(common),
    }


def count_rows_whose_hash_is_shared(
    source_hash: pd.DataFrame, shared: set[tuple[int, int]]
) -> int:
    return int(sum((int(a), int(b)) in shared for a, b in source_hash.itertuples(index=False, name=None)))


def feature_conflict_audit(
    features: pd.DataFrame,
    labels: pd.Series,
) -> tuple[dict[str, int], pd.DataFrame]:
    hashes = double_row_hash(features)
    temp = hashes.copy()
    temp["label"] = labels.astype(str).to_numpy()

    grouped = temp.groupby(["h1", "h2"], sort=False)["label"].agg(
        row_count="size",
        unique_labels="nunique",
    ).reset_index()

    conflicting = grouped[grouped["unique_labels"] > 1].copy()
    duplicated = grouped[grouped["row_count"] > 1].copy()

    summary = {
        "feature_unique_fingerprints": int(len(grouped)),
        "feature_duplicate_fingerprint_groups": int(len(duplicated)),
        "rows_in_feature_duplicate_groups": int(duplicated["row_count"].sum()) if not duplicated.empty else 0,
        "conflicting_label_fingerprint_groups": int(len(conflicting)),
        "rows_in_conflicting_label_groups": int(conflicting["row_count"].sum()) if not conflicting.empty else 0,
    }
    return summary, conflicting


def candidate_group_time_columns(df: pd.DataFrame, dataset: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    n = len(df)
    for col in df.columns:
        if not GROUP_TIME_PATTERN.search(str(col)):
            continue
        series = df[col]
        unique = int(series.nunique(dropna=True))
        rows.append({
            "dataset": dataset,
            "column": col,
            "dtype": str(series.dtype),
            "non_missing": int(series.notna().sum()),
            "missing": int(series.isna().sum()),
            "unique_non_missing": unique,
            "unique_ratio": float(unique / max(n, 1)),
            "example_values": " | ".join(series.dropna().astype(str).head(3).tolist()),
        })
    return rows


def split_indices(y: pd.Series, seed: int, test_size: float = 0.20, val_size: float = 0.10):
    indices = np.arange(len(y))
    idx_temp, idx_test, y_temp, _ = train_test_split(
        indices,
        y.to_numpy(),
        test_size=test_size,
        random_state=seed,
        stratify=y.to_numpy(),
    )
    adjusted_val_size = val_size / (1.0 - test_size)
    idx_train, idx_val = train_test_split(
        idx_temp,
        test_size=adjusted_val_size,
        random_state=seed,
        stratify=y_temp,
    )
    return np.asarray(idx_train), np.asarray(idx_val), np.asarray(idx_test)


def task_labels(df: pd.DataFrame, label_col: str, task: str, normal_labels: list[object]) -> pd.Series:
    raw = df[label_col]
    if task == "binary":
        return make_binary_labels(raw, normal_labels).astype(int)
    if task == "multiclass":
        # Stable factorization is enough for stratification; model encoding is audited elsewhere.
        codes, _ = pd.factorize(raw.astype(str), sort=True)
        return pd.Series(codes, index=df.index)
    raise ValueError(f"Unknown task: {task}")


def cross_split_overlap_rows(
    feature_hashes: pd.DataFrame,
    raw_labels: pd.Series,
    task_labels_series: pd.Series,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
    split_a: str,
    split_b: str,
) -> dict[str, object]:
    a_hash = feature_hashes.iloc[idx_a].reset_index(drop=True)
    b_hash = feature_hashes.iloc[idx_b].reset_index(drop=True)
    a_set = pair_set(a_hash)
    b_set = pair_set(b_hash)
    shared = a_set.intersection(b_set)

    if not shared:
        return {
            "split_a": split_a,
            "split_b": split_b,
            "rows_a": len(idx_a),
            "rows_b": len(idx_b),
            "shared_unique_feature_fingerprints": 0,
            "rows_a_with_shared_fingerprint": 0,
            "rows_b_with_shared_fingerprint": 0,
            "shared_fingerprints_with_raw_label_conflict": 0,
            "shared_fingerprints_with_task_label_conflict": 0,
        }

    rows_a_shared = count_rows_whose_hash_is_shared(a_hash, shared)
    rows_b_shared = count_rows_whose_hash_is_shared(b_hash, shared)

    def _conflict_count(label_series: pd.Series) -> int:
        a_tmp = a_hash.copy()
        a_tmp["label"] = label_series.iloc[idx_a].astype(str).to_numpy()
        b_tmp = b_hash.copy()
        b_tmp["label"] = label_series.iloc[idx_b].astype(str).to_numpy()
        both = pd.concat([a_tmp, b_tmp], ignore_index=True)
        pair_index = pd.MultiIndex.from_frame(both[["h1", "h2"]])
        shared_index = pd.MultiIndex.from_tuples(list(shared), names=["h1", "h2"])
        both = both[pair_index.isin(shared_index)]
        return int((both.groupby(["h1", "h2"])["label"].nunique() > 1).sum())

    raw_conflict_count = _conflict_count(raw_labels)
    task_conflict_count = _conflict_count(task_labels_series)

    return {
        "split_a": split_a,
        "split_b": split_b,
        "rows_a": len(idx_a),
        "rows_b": len(idx_b),
        "shared_unique_feature_fingerprints": len(shared),
        "rows_a_with_shared_fingerprint": rows_a_shared,
        "rows_b_with_shared_fingerprint": rows_b_shared,
        "shared_fingerprints_with_raw_label_conflict": raw_conflict_count,
        "shared_fingerprints_with_task_label_conflict": task_conflict_count,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing the four exact CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/integrity_audit"),
        help="Directory for audit outputs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, object]] = []
    integrity_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    conflict_rows: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []
    split_overlap_rows: list[dict[str, object]] = []

    for dataset, spec in DATASET_SPECS.items():
        path = data_dir / spec["filename"]
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset file: {path}")

        print(f"[audit] Loading {dataset}: {path}", flush=True)
        df = pd.read_csv(path, low_memory=False)
        label_col = spec["label_column"]
        if label_col not in df.columns:
            raise ValueError(f"{dataset}: missing label column {label_col!r}")

        manifest = FileManifestRow(
            dataset=dataset,
            filename=path.name,
            path=str(path),
            size_bytes=path.stat().st_size,
            sha256=sha256_file(path),
            rows=len(df),
            columns=df.shape[1],
            label_column=label_col,
        )
        manifest_rows.append(asdict(manifest))

        exact_full_duplicates = int(df.duplicated(keep=False).sum())
        exact_full_duplicates_removed = int(df.duplicated().sum())
        cleaned = clean_like_legacy(df, label_col)
        features = cleaned[model_feature_columns(cleaned, label_col)].copy()
        labels_raw = cleaned[label_col].copy()

        conflict_summary, conflicts = feature_conflict_audit(features, labels_raw)
        conflict_rows.append({"dataset": dataset, **conflict_summary})

        integrity_rows.append({
            "dataset": dataset,
            "input_rows": len(df),
            "input_columns": df.shape[1],
            "exact_full_duplicate_rows_including_all_copies": exact_full_duplicates,
            "exact_full_duplicate_rows_removed_keep_first": exact_full_duplicates_removed,
            "post_clean_rows": len(cleaned),
            "post_clean_columns": cleaned.shape[1],
            "model_feature_columns_before_train_only_filtering": features.shape[1],
            "all_empty_columns_removed": int(df.shape[1] - cleaned.shape[1]),
            "rows_with_any_missing_before_cleaning": int(df.isna().any(axis=1).sum()),
            "rows_with_any_missing_after_cleaning": int(cleaned.isna().any(axis=1).sum()),
            **conflict_summary,
        })

        for stage, stage_df in [("input", df), ("post_exact_dedup", cleaned)]:
            counts = stage_df[label_col].astype(str).value_counts(dropna=False)
            for label, count in counts.items():
                class_rows.append({
                    "dataset": dataset,
                    "stage": stage,
                    "label": label,
                    "count": int(count),
                })

        candidate_rows.extend(candidate_group_time_columns(cleaned, dataset))

        # Hash the actual model-feature columns once, before fitted preprocessing.
        feature_hashes = double_row_hash(features)

        for task in TASKS:
            y_task = task_labels(cleaned, label_col, task, spec["normal_labels"])
            for seed in SEEDS:
                idx_train, idx_val, idx_test = split_indices(y_task, seed)
                for split_a, idx_a, split_b, idx_b in [
                    ("train", idx_train, "validation", idx_val),
                    ("train", idx_train, "test", idx_test),
                    ("validation", idx_val, "test", idx_test),
                ]:
                    row = cross_split_overlap_rows(
                        feature_hashes=feature_hashes,
                        raw_labels=labels_raw,
                        task_labels_series=y_task,
                        idx_a=idx_a,
                        idx_b=idx_b,
                        split_a=split_a,
                        split_b=split_b,
                    )
                    row.update({
                        "dataset": dataset,
                        "task": task,
                        "seed": seed,
                    })
                    split_overlap_rows.append(row)

        # Save hashed conflicting groups only; raw data are intentionally not exported.
        if not conflicts.empty:
            conflict_fp = output_dir / f"{dataset}_conflicting_feature_fingerprints.csv"
            conflicts.to_csv(conflict_fp, index=False)

        print(f"[audit] Completed {dataset}", flush=True)

    pd.DataFrame(manifest_rows).to_csv(output_dir / "dataset_file_manifest.csv", index=False)
    pd.DataFrame(integrity_rows).to_csv(output_dir / "dataset_integrity_summary.csv", index=False)
    pd.DataFrame(class_rows).to_csv(output_dir / "class_counts_before_after_cleaning.csv", index=False)
    pd.DataFrame(conflict_rows).to_csv(output_dir / "feature_conflict_summary.csv", index=False)
    pd.DataFrame(candidate_rows).to_csv(output_dir / "candidate_group_time_columns.csv", index=False)
    pd.DataFrame(split_overlap_rows).to_csv(output_dir / "split_overlap_audit.csv", index=False)

    metadata = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "script": Path(__file__).name,
        "python": sys.version,
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "seeds": SEEDS,
        "tasks": TASKS,
        "legacy_cleaning_reproduced": [
            "drop exact full-row duplicates before splitting",
            "replace +/- infinity with missing",
            "drop all-empty columns",
        ],
        "fingerprint_method": "two independent pandas uint64 row hashes (128 bits total)",
        "limitations": [
            "This script audits exact feature equality, not distance-based near duplicates.",
            "Candidate group/time columns require dataset-specific scientific interpretation.",
            "Any non-zero hash-based label conflict should be verified against exact raw rows before publication.",
        ],
    }
    (output_dir / "audit_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"[audit] Outputs written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

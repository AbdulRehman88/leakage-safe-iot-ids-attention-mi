from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


KNOWN_LABEL_COLUMNS = {
    "Label", "label", "target", "Attack_label", "Attack_type",
    "class1", "class2", "class3",
}

HASH_KEY_1 = "idsauditkey00001"
HASH_KEY_2 = "idsauditkey00002"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_label(value: object) -> str:
    return str(value).strip().lower()


def make_binary_label(value: object) -> int:
    return 0 if normalize_label(value) == "benign" else 1


def feature_fingerprints(frame: pd.DataFrame) -> pd.Series:
    h1 = pd.util.hash_pandas_object(
        frame,
        index=False,
        categorize=True,
        hash_key=HASH_KEY_1,
    ).to_numpy(dtype=np.uint64)

    h2 = pd.util.hash_pandas_object(
        frame,
        index=False,
        categorize=True,
        hash_key=HASH_KEY_2,
    ).to_numpy(dtype=np.uint64)

    return pd.Series(
        [f"{int(a):016x}{int(b):016x}" for a, b in zip(h1, h2)],
        index=frame.index,
        name="feature_fingerprint",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exact verification of MQTT feature-identical conflicting-label groups."
    )
    parser.add_argument(
        "--data-file",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/mqtt_conflict_verification"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_file = args.data_file.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[verify] Loading: {data_file}")
    original = pd.read_csv(data_file, low_memory=False)

    if "target" not in original.columns:
        raise ValueError("MQTT label column 'target' is missing.")

    input_rows = len(original)
    duplicate_rows_removed = int(original.duplicated().sum())

    cleaned = original.drop_duplicates().copy()
    cleaned.insert(0, "source_row_id", cleaned.index.astype(int))
    cleaned = cleaned.reset_index(drop=True)
    cleaned.insert(0, "clean_row_id", np.arange(len(cleaned), dtype=int))

    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    cleaned = cleaned.dropna(axis=1, how="all")

    feature_columns = [
        column
        for column in cleaned.columns
        if column not in KNOWN_LABEL_COLUMNS
        and column not in {"clean_row_id", "source_row_id"}
    ]

    features = cleaned[feature_columns].copy()
    fingerprints = feature_fingerprints(features)

    row_map = pd.DataFrame({
        "clean_row_id": cleaned["clean_row_id"],
        "source_row_id": cleaned["source_row_id"],
        "feature_fingerprint": fingerprints,
        "target": cleaned["target"].astype(str),
        "binary_label": cleaned["target"].map(make_binary_label).astype(int),
    })

    group_size = row_map.groupby("feature_fingerprint")["clean_row_id"].transform("size")
    raw_label_count = row_map.groupby("feature_fingerprint")["target"].transform("nunique")
    binary_label_count = row_map.groupby("feature_fingerprint")["binary_label"].transform("nunique")

    row_map["group_size"] = group_size
    row_map["is_feature_duplicate_group"] = group_size > 1
    row_map["is_multiclass_conflicting_group"] = raw_label_count > 1
    row_map["is_binary_conflicting_group"] = binary_label_count > 1

    duplicate_rows = row_map[row_map["is_feature_duplicate_group"]].copy()

    group_rows = []
    hash_collision_groups = []

    for fingerprint, group in duplicate_rows.groupby(
        "feature_fingerprint",
        sort=True,
    ):
        positional_indices = group["clean_row_id"].astype(int).tolist()
        exact_feature_rows = features.iloc[positional_indices]

        exact_equal = bool(
            (exact_feature_rows.nunique(dropna=False) <= 1).all()
        )

        if not exact_equal:
            hash_collision_groups.append(fingerprint)

        raw_counts = (
            group["target"]
            .value_counts()
            .sort_index()
            .to_dict()
        )

        binary_counts = (
            group["binary_label"]
            .value_counts()
            .sort_index()
            .to_dict()
        )

        group_rows.append({
            "feature_fingerprint": fingerprint,
            "row_count": len(group),
            "exact_feature_equality_verified": exact_equal,
            "multiclass_unique_labels": group["target"].nunique(),
            "multiclass_labels": " | ".join(sorted(group["target"].unique())),
            "multiclass_label_counts": " | ".join(
                f"{label}:{count}" for label, count in raw_counts.items()
            ),
            "binary_unique_labels": group["binary_label"].nunique(),
            "binary_label_counts": " | ".join(
                f"{label}:{count}" for label, count in binary_counts.items()
            ),
            "multiclass_conflict": group["target"].nunique() > 1,
            "binary_conflict": group["binary_label"].nunique() > 1,
            "clean_row_ids": " | ".join(map(str, positional_indices)),
            "source_row_ids": " | ".join(
                map(str, group["source_row_id"].astype(int).tolist())
            ),
        })

    group_summary = pd.DataFrame(group_rows)

    if hash_collision_groups:
        collision_file = output_dir / "mqtt_hash_collision_groups.txt"
        collision_file.write_text(
            "\n".join(hash_collision_groups),
            encoding="utf-8",
        )
        raise RuntimeError(
            f"Hash collision or non-identical rows detected in "
            f"{len(hash_collision_groups)} fingerprint groups."
        )

    conflict_groups = group_summary[
        group_summary["multiclass_conflict"]
    ].copy()

    conflict_rows = row_map[
        row_map["is_multiclass_conflicting_group"]
    ].copy()

    label_pattern_summary = (
        conflict_groups
        .groupby(
            [
                "multiclass_labels",
                "multiclass_label_counts",
                "binary_conflict",
            ],
            as_index=False,
        )
        .agg(
            group_count=("feature_fingerprint", "size"),
            total_rows=("row_count", "sum"),
        )
        .sort_values(
            ["group_count", "total_rows"],
            ascending=False,
        )
    )

    row_map.to_csv(
        output_dir / "mqtt_all_clean_rows_group_map.csv",
        index=False,
    )

    group_summary.to_csv(
        output_dir / "mqtt_duplicate_feature_group_summary.csv",
        index=False,
    )

    conflict_groups.to_csv(
        output_dir / "mqtt_conflicting_feature_group_summary.csv",
        index=False,
    )

    conflict_rows.to_csv(
        output_dir / "mqtt_conflicting_feature_rows.csv",
        index=False,
    )

    label_pattern_summary.to_csv(
        output_dir / "mqtt_conflicting_label_pattern_summary.csv",
        index=False,
    )

    verification = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_file": str(data_file),
        "dataset_sha256": sha256_file(data_file),
        "input_rows": input_rows,
        "exact_full_rows_removed": duplicate_rows_removed,
        "post_clean_rows": len(cleaned),
        "feature_columns_used_for_equality": len(feature_columns),
        "unique_feature_fingerprints": int(row_map["feature_fingerprint"].nunique()),
        "feature_duplicate_groups": int(
            row_map.loc[
                row_map["is_feature_duplicate_group"],
                "feature_fingerprint",
            ].nunique()
        ),
        "rows_in_feature_duplicate_groups": int(
            row_map["is_feature_duplicate_group"].sum()
        ),
        "multiclass_conflicting_groups": int(
            row_map.loc[
                row_map["is_multiclass_conflicting_group"],
                "feature_fingerprint",
            ].nunique()
        ),
        "rows_in_multiclass_conflicting_groups": int(
            row_map["is_multiclass_conflicting_group"].sum()
        ),
        "binary_conflicting_groups": int(
            row_map.loc[
                row_map["is_binary_conflicting_group"],
                "feature_fingerprint",
            ].nunique()
        ),
        "rows_in_binary_conflicting_groups": int(
            row_map["is_binary_conflicting_group"].sum()
        ),
        "all_duplicate_fingerprint_groups_exactly_verified": bool(
            group_summary["exact_feature_equality_verified"].all()
        ),
        "hash_collision_groups": 0,
    }

    (output_dir / "mqtt_exact_verification.json").write_text(
        json.dumps(verification, indent=2),
        encoding="utf-8",
    )

    print("[verify] Exact verification completed.")
    print(json.dumps(verification, indent=2))
    print(f"[verify] Outputs written to: {output_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
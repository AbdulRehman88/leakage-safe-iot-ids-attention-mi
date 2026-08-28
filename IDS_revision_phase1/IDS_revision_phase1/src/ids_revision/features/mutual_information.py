from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif


@dataclass(frozen=True)
class MISelection:
    requested_k: int
    effective_k: int
    selected_indices: np.ndarray
    selected_indices_by_rank: np.ndarray
    selected_feature_names: tuple[str, ...]
    selected_feature_names_by_rank: tuple[str, ...]

    def transform(self, values: np.ndarray) -> np.ndarray:
        array = np.asarray(values)

        if array.ndim != 2:
            raise ValueError(
                "MISelection.transform expects a two-dimensional array."
            )

        if array.shape[1] <= int(self.selected_indices.max()):
            raise ValueError(
                "Input array has fewer columns than required by "
                "the selected feature indices."
            )

        return np.ascontiguousarray(
            array[:, self.selected_indices]
        )


@dataclass(frozen=True)
class MutualInformationRanking:
    feature_names: tuple[str, ...]
    scores: np.ndarray
    ranking: np.ndarray
    discrete_mask: np.ndarray
    random_state: int
    n_neighbors: int
    training_rows: int

    @property
    def number_of_features(self) -> int:
        return len(self.feature_names)

    @property
    def feature_order_sha256(self) -> str:
        payload = "\n".join(
            self.feature_names
        ).encode("utf-8")

        return hashlib.sha256(payload).hexdigest()

    def select(self, requested_k: int) -> MISelection:
        requested_k = int(requested_k)

        if requested_k < 1:
            raise ValueError("requested_k must be at least 1.")

        effective_k = min(
            requested_k,
            self.number_of_features,
        )

        selected_by_rank = np.asarray(
            self.ranking[:effective_k],
            dtype=np.int64,
        )

        # Preserve the original model-feature order after selecting
        # the highest-ranked features.
        selected_model_order = np.sort(
            selected_by_rank
        )

        names_by_rank = tuple(
            self.feature_names[index]
            for index in selected_by_rank
        )

        names_model_order = tuple(
            self.feature_names[index]
            for index in selected_model_order
        )

        return MISelection(
            requested_k=requested_k,
            effective_k=effective_k,
            selected_indices=selected_model_order,
            selected_indices_by_rank=selected_by_rank,
            selected_feature_names=names_model_order,
            selected_feature_names_by_rank=names_by_rank,
        )


def canonicalize_k_grid(
    requested_k_values: Iterable[int],
    number_of_features: int,
) -> list[dict[str, int | bool]]:
    number_of_features = int(number_of_features)

    if number_of_features < 1:
        raise ValueError(
            "number_of_features must be at least 1."
        )

    records: list[dict[str, int | bool]] = []
    first_requested_for_effective: dict[int, int] = {}

    for raw_value in requested_k_values:
        requested_k = int(raw_value)

        if requested_k < 1:
            raise ValueError(
                f"Invalid requested k value: {requested_k}"
            )

        effective_k = min(
            requested_k,
            number_of_features,
        )

        duplicate = (
            effective_k
            in first_requested_for_effective
        )

        if not duplicate:
            first_requested_for_effective[
                effective_k
            ] = requested_k

        records.append({
            "requested_k": requested_k,
            "effective_k": effective_k,
            "is_duplicate_effective_k": duplicate,
            "canonical_requested_k":
                first_requested_for_effective[
                    effective_k
                ],
        })

    return records


def unique_effective_k_values(
    requested_k_values: Iterable[int],
    number_of_features: int,
) -> list[int]:
    records = canonicalize_k_grid(
        requested_k_values=requested_k_values,
        number_of_features=number_of_features,
    )

    return [
        int(record["effective_k"])
        for record in records
        if not bool(
            record["is_duplicate_effective_k"]
        )
    ]


def build_discrete_mask(
    feature_names: Sequence[str],
    categorical_feature_names: Iterable[str],
) -> np.ndarray:
    names = tuple(str(name) for name in feature_names)
    categorical_set = {
        str(name)
        for name in categorical_feature_names
    }

    unknown = categorical_set - set(names)

    if unknown:
        raise KeyError(
            "Categorical feature names are not present in the "
            f"model feature list: {sorted(unknown)}"
        )

    return np.asarray(
        [
            name in categorical_set
            for name in names
        ],
        dtype=bool,
    )


def fit_mutual_information_ranking(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: Sequence[str],
    categorical_feature_names: Iterable[str],
    random_state: int,
    n_neighbors: int = 3,
) -> MutualInformationRanking:
    X_array = np.asarray(
        X_train,
        dtype=np.float32,
    )

    y_array = np.asarray(
        y_train,
        dtype=np.int64,
    )

    names = tuple(
        str(name)
        for name in feature_names
    )

    if X_array.ndim != 2:
        raise ValueError(
            "X_train must be a two-dimensional array."
        )

    if y_array.ndim != 1:
        raise ValueError(
            "y_train must be a one-dimensional array."
        )

    if len(X_array) != len(y_array):
        raise ValueError(
            "X_train and y_train contain different numbers "
            "of observations."
        )

    if X_array.shape[1] != len(names):
        raise ValueError(
            "Feature-name count does not match X_train columns."
        )

    if len(set(names)) != len(names):
        raise ValueError(
            "Feature names must be unique."
        )

    if not np.isfinite(X_array).all():
        raise ValueError(
            "X_train contains non-finite values."
        )

    if np.unique(y_array).size < 2:
        raise ValueError(
            "Mutual information requires at least two classes."
        )

    n_neighbors = int(n_neighbors)

    if n_neighbors < 1:
        raise ValueError(
            "n_neighbors must be at least 1."
        )

    discrete_mask = build_discrete_mask(
        feature_names=names,
        categorical_feature_names=
            categorical_feature_names,
    )

    scores = mutual_info_classif(
        X=X_array,
        y=y_array,
        discrete_features=discrete_mask,
        n_neighbors=n_neighbors,
        copy=True,
        random_state=int(random_state),
    )

    scores = np.asarray(
        scores,
        dtype=np.float64,
    )

    if scores.shape != (X_array.shape[1],):
        raise RuntimeError(
            "Unexpected mutual-information score shape."
        )

    if not np.isfinite(scores).all():
        raise RuntimeError(
            "Mutual-information scores contain non-finite values."
        )

    feature_indices = np.arange(
        X_array.shape[1],
        dtype=np.int64,
    )

    # Primary order: descending MI score.
    # Tie-break: ascending original feature index.
    ranking = np.lexsort(
        (
            feature_indices,
            -scores,
        )
    ).astype(np.int64)

    return MutualInformationRanking(
        feature_names=names,
        scores=scores,
        ranking=ranking,
        discrete_mask=discrete_mask,
        random_state=int(random_state),
        n_neighbors=n_neighbors,
        training_rows=len(X_array),
    )


def save_mutual_information_ranking(
    ranking: MutualInformationRanking,
    output_directory: str | Path,
    requested_k_values: Iterable[int],
    context: dict | None = None,
) -> tuple[Path, Path]:
    output_path = Path(output_directory)
    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    rank_position = np.empty(
        ranking.number_of_features,
        dtype=np.int64,
    )

    rank_position[ranking.ranking] = np.arange(
        1,
        ranking.number_of_features + 1,
        dtype=np.int64,
    )

    score_table = pd.DataFrame({
        "feature_index": np.arange(
            ranking.number_of_features,
            dtype=np.int64,
        ),
        "feature_name": ranking.feature_names,
        "mi_score": ranking.scores,
        "rank": rank_position,
        "is_discrete":
            ranking.discrete_mask.astype(bool),
    }).sort_values(
        ["rank", "feature_index"],
        kind="stable",
    )

    score_path = output_path / "mi_scores.csv"

    score_table.to_csv(
        score_path,
        index=False,
    )

    k_grid = canonicalize_k_grid(
        requested_k_values=requested_k_values,
        number_of_features=
            ranking.number_of_features,
    )

    selections = []

    for record in k_grid:
        selection = ranking.select(
            int(record["requested_k"])
        )

        selections.append({
            **record,
            "selected_indices":
                selection.selected_indices.tolist(),
            "selected_feature_names":
                list(
                    selection.selected_feature_names
                ),
            "selected_feature_names_by_rank":
                list(
                    selection.selected_feature_names_by_rank
                ),
        })

    manifest = {
        "method": "mutual_info_classif",
        "fit_scope": "training_only",
        "training_rows": ranking.training_rows,
        "number_of_features":
            ranking.number_of_features,
        "random_state": ranking.random_state,
        "n_neighbors": ranking.n_neighbors,
        "feature_order_sha256":
            ranking.feature_order_sha256,
        "requested_k_grid": k_grid,
        "unique_effective_k_values":
            unique_effective_k_values(
                requested_k_values=
                    requested_k_values,
                number_of_features=
                    ranking.number_of_features,
            ),
        "selections": selections,
        "context": context or {},
    }

    manifest_path = (
        output_path
        / "mi_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    return score_path, manifest_path
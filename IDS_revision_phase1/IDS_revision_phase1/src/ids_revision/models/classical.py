from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from ids_revision.training.neural_trainer import (
    classification_metrics,
    compute_training_class_weights,
)


SUPPORTED_CLASSICAL_BASELINES = (
    "RandomForest",
    "XGBoost",
)


@dataclass
class ClassicalTrainingResult:
    model: ClassifierMixin
    model_name: str
    parameters: dict[str, Any]
    validation_metrics: dict[str, float]
    class_weights: np.ndarray
    runtime_seconds: float
    training_rows: int
    validation_rows: int
    test_metrics_computed: bool = False


def canonical_baseline_name(
    model_name: str,
) -> str:
    normalized = (
        str(model_name)
        .strip()
        .lower()
        .replace("_", "")
        .replace("-", "")
        .replace(" ", "")
    )

    aliases = {
        "randomforest": "RandomForest",
        "rf": "RandomForest",
        "xgboost": "XGBoost",
        "xgb": "XGBoost",
    }

    if normalized not in aliases:
        raise ValueError(
            f"Unsupported classical baseline: {model_name}. "
            f"Expected one of "
            f"{SUPPORTED_CLASSICAL_BASELINES}."
        )

    return aliases[normalized]


def _validate_arrays(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    train_features = np.asarray(
        X_train,
        dtype=np.float32,
    )

    train_labels = np.asarray(
        y_train,
        dtype=np.int64,
    )

    validation_features = np.asarray(
        X_validation,
        dtype=np.float32,
    )

    validation_labels = np.asarray(
        y_validation,
        dtype=np.int64,
    )

    if train_features.ndim != 2:
        raise ValueError(
            "X_train must be two-dimensional."
        )

    if validation_features.ndim != 2:
        raise ValueError(
            "X_validation must be two-dimensional."
        )

    if len(train_features) != len(train_labels):
        raise ValueError(
            "Training feature and label counts differ."
        )

    if (
        len(validation_features)
        != len(validation_labels)
    ):
        raise ValueError(
            "Validation feature and label counts differ."
        )

    if (
        train_features.shape[1]
        != validation_features.shape[1]
    ):
        raise ValueError(
            "Training and validation feature counts differ."
        )

    if not np.isfinite(train_features).all():
        raise ValueError(
            "Training features contain non-finite values."
        )

    if not np.isfinite(
        validation_features
    ).all():
        raise ValueError(
            "Validation features contain non-finite values."
        )

    return (
        train_features,
        train_labels,
        validation_features,
        validation_labels,
    )


def build_classical_model(
    model_name: str,
    parameters: dict[str, Any],
    number_of_classes: int,
    tree_seed: int,
    n_jobs: int,
    class_weights: np.ndarray,
) -> ClassifierMixin:
    canonical_name = canonical_baseline_name(
        model_name
    )

    number_of_classes = int(
        number_of_classes
    )

    if number_of_classes < 2:
        raise ValueError(
            "number_of_classes must be at least two."
        )

    if len(class_weights) != number_of_classes:
        raise ValueError(
            "Class-weight count does not match "
            "number_of_classes."
        )

    class_weight_dictionary = {
        class_index: float(
            class_weights[class_index]
        )
        for class_index in range(
            number_of_classes
        )
    }

    if canonical_name == "RandomForest":
        model = RandomForestClassifier(
            n_estimators=int(
                parameters["n_estimators"]
            ),
            max_depth=(
                None
                if parameters["max_depth"] is None
                else int(
                    parameters["max_depth"]
                )
            ),
            max_features=parameters[
                "max_features"
            ],
            min_samples_leaf=int(
                parameters[
                    "min_samples_leaf"
                ]
            ),
            criterion="gini",
            bootstrap=True,
            class_weight=
                class_weight_dictionary,
            random_state=int(tree_seed),
            n_jobs=int(n_jobs),
            verbose=0,
        )

        return model

    objective = (
        "binary:logistic"
        if number_of_classes == 2
        else "multi:softprob"
    )

    evaluation_metric = (
        "logloss"
        if number_of_classes == 2
        else "mlogloss"
    )

    xgboost_parameters: dict[str, Any] = {
        "n_estimators": int(
            parameters["n_estimators"]
        ),
        "max_depth": int(
            parameters["max_depth"]
        ),
        "learning_rate": float(
            parameters["learning_rate"]
        ),
        "subsample": float(
            parameters["subsample"]
        ),
        "colsample_bytree": float(
            parameters["colsample_bytree"]
        ),
        "min_child_weight": float(
            parameters["min_child_weight"]
        ),
        "objective": objective,
        "eval_metric": evaluation_metric,
        "tree_method": "hist",
        "random_state": int(tree_seed),
        "n_jobs": int(n_jobs),
        "verbosity": 0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
    }

    if number_of_classes > 2:
        xgboost_parameters[
            "num_class"
        ] = number_of_classes

    return XGBClassifier(
        **xgboost_parameters
    )


def fit_classical_model(
    model_name: str,
    parameters: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    number_of_classes: int,
    tree_seed: int,
    n_jobs: int,
) -> ClassicalTrainingResult:
    (
        train_features,
        train_labels,
        validation_features,
        validation_labels,
    ) = _validate_arrays(
        X_train=X_train,
        y_train=y_train,
        X_validation=X_validation,
        y_validation=y_validation,
    )

    class_weights = (
        compute_training_class_weights(
            y_train=train_labels,
            number_of_classes=
                number_of_classes,
        )
    )

    model = build_classical_model(
        model_name=model_name,
        parameters=parameters,
        number_of_classes=
            number_of_classes,
        tree_seed=tree_seed,
        n_jobs=n_jobs,
        class_weights=class_weights,
    )

    canonical_name = canonical_baseline_name(
        model_name
    )

    start_time = time.perf_counter()

    if canonical_name == "XGBoost":
        training_sample_weights = (
            class_weights[
                train_labels
            ]
        )

        model.fit(
            train_features,
            train_labels,
            sample_weight=
                training_sample_weights,
            verbose=False,
        )
    else:
        model.fit(
            train_features,
            train_labels,
        )

    runtime_seconds = (
        time.perf_counter()
        - start_time
    )

    validation_predictions = model.predict(
        validation_features
    ).astype(np.int64)

    validation_metrics = (
        classification_metrics(
            y_true=validation_labels,
            y_predicted=
                validation_predictions,
        )
    )

    validation_probabilities = (
        model.predict_proba(
            validation_features
        )
    )

    validation_probabilities = np.asarray(
        validation_probabilities,
        dtype=np.float32,
    )

    if (
        validation_probabilities.shape
        != (
            len(validation_labels),
            int(number_of_classes),
        )
    ):
        raise RuntimeError(
            "Unexpected validation-probability shape: "
            f"{validation_probabilities.shape}"
        )

    expected_classes = np.arange(
        number_of_classes,
        dtype=np.int64,
    )

    learned_classes = np.asarray(
        model.classes_,
        dtype=np.int64,
    )

    if not np.array_equal(
        learned_classes,
        expected_classes,
    ):
        raise RuntimeError(
            "Classical model class ordering does not "
            "match the encoded task labels."
        )

    return ClassicalTrainingResult(
        model=model,
        model_name=canonical_name,
        parameters=dict(parameters),
        validation_metrics=
            validation_metrics,
        class_weights=class_weights,
        runtime_seconds=float(
            runtime_seconds
        ),
        training_rows=len(
            train_labels
        ),
        validation_rows=len(
            validation_labels
        ),
        test_metrics_computed=False,
    )


def predict_classical_model(
    model: ClassifierMixin,
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    features = np.asarray(
        X,
        dtype=np.float32,
    )

    if features.ndim != 2:
        raise ValueError(
            "Prediction features must be two-dimensional."
        )

    if not np.isfinite(features).all():
        raise ValueError(
            "Prediction features contain non-finite values."
        )

    predictions = model.predict(
        features
    ).astype(np.int64)

    probabilities = np.asarray(
        model.predict_proba(features),
        dtype=np.float32,
    )

    return predictions, probabilities
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ids_revision.utils.seeding import (
    make_torch_generator,
    seed_dataloader_worker,
    seed_everything,
)


@dataclass
class NeuralTrainingResult:
    model: nn.Module
    best_epoch: int
    epochs_completed: int
    best_validation_loss: float
    validation_metrics: dict[str, float]
    class_weights: np.ndarray
    history: pd.DataFrame
    runtime_seconds: float
    device: str
    stopped_early: bool


def resolve_device(
    configured_device: str,
) -> torch.device:
    value = str(configured_device).strip().lower()

    if value == "auto":
        return torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable."
        )

    return torch.device(value)


def compute_training_class_weights(
    y_train: np.ndarray,
    number_of_classes: int,
) -> np.ndarray:
    labels = np.asarray(
        y_train,
        dtype=np.int64,
    )

    counts = np.bincount(
        labels,
        minlength=int(number_of_classes),
    ).astype(np.float64)

    if np.any(counts == 0):
        missing_classes = np.where(
            counts == 0
        )[0].tolist()

        raise ValueError(
            "Training split is missing classes: "
            f"{missing_classes}"
        )

    weights = (
        len(labels)
        / (
            float(number_of_classes)
            * counts
        )
    )

    return weights.astype(np.float32)


def classification_metrics(
    y_true: np.ndarray,
    y_predicted: np.ndarray,
) -> dict[str, float]:
    true_labels = np.asarray(
        y_true,
        dtype=np.int64,
    )

    predicted_labels = np.asarray(
        y_predicted,
        dtype=np.int64,
    )

    return {
        "accuracy": float(
            accuracy_score(
                true_labels,
                predicted_labels,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                true_labels,
                predicted_labels,
            )
        ),
        "macro_f1": float(
            f1_score(
                true_labels,
                predicted_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                true_labels,
                predicted_labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "macro_precision": float(
            precision_score(
                true_labels,
                predicted_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                true_labels,
                predicted_labels,
                average="macro",
                zero_division=0,
            )
        ),
    }


def _make_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    loader_seed: int,
    num_workers: int,
    pin_memory: bool,
    training_loader: bool,
) -> DataLoader:
    features = torch.from_numpy(
        np.array(
            X,
            dtype=np.float32,
            order="C",
            copy=True,
        )
    )

    labels = torch.from_numpy(
        np.array(
            y,
            dtype=np.int64,
            order="C",
            copy=True,
        )
    )

    dataset = TensorDataset(
        features,
        labels,
    )

    batch_size = min(
        int(batch_size),
        len(dataset),
    )

    if batch_size < 2 and training_loader:
        raise ValueError(
            "Training requires at least two observations."
        )

    # BatchNorm cannot train on a final batch containing one
    # observation. Only that single remainder is omitted.
    drop_last = bool(
        training_loader
        and len(dataset) > batch_size
        and len(dataset) % batch_size == 1
    )

    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=int(num_workers),
        pin_memory=pin_memory,
        drop_last=drop_last,
        generator=(
            make_torch_generator(loader_seed)
            if shuffle
            else None
        ),
        worker_init_fn=(
            seed_dataloader_worker
            if int(num_workers) > 0
            else None
        ),
        persistent_workers=bool(
            int(num_workers) > 0
        ),
    )


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    model.eval()

    losses: list[float] = []
    targets: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []

    with torch.inference_mode():
        for features, labels in loader:
            features = features.to(
                device,
                non_blocking=True,
            )

            labels = labels.to(
                device,
                non_blocking=True,
            )

            logits = model(features)
            loss = criterion(
                logits,
                labels,
            )

            batch_size = int(
                labels.shape[0]
            )

            losses.append(
                float(loss.item())
                * batch_size
            )

            probability = torch.softmax(
                logits,
                dim=1,
            )

            predicted = torch.argmax(
                logits,
                dim=1,
            )

            targets.append(
                labels.detach()
                .cpu()
                .numpy()
            )

            predictions.append(
                predicted.detach()
                .cpu()
                .numpy()
            )

            probabilities.append(
                probability.detach()
                .cpu()
                .numpy()
            )

    y_true = np.concatenate(
        targets
    ).astype(np.int64)

    y_predicted = np.concatenate(
        predictions
    ).astype(np.int64)

    y_probability = np.concatenate(
        probabilities
    ).astype(np.float32)

    average_loss = (
        sum(losses)
        / len(y_true)
    )

    return (
        float(average_loss),
        y_true,
        y_predicted,
        y_probability,
    )


def train_neural_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    number_of_classes: int,
    model_seed: int,
    loader_seed: int,
    training_config: dict[str, Any],
) -> NeuralTrainingResult:
    if len(X_train) != len(y_train):
        raise ValueError(
            "Training feature and label counts differ."
        )

    if len(X_validation) != len(
        y_validation
    ):
        raise ValueError(
            "Validation feature and label counts differ."
        )

    if X_train.ndim != 2:
        raise ValueError(
            "X_train must be two-dimensional."
        )

    if X_validation.ndim != 2:
        raise ValueError(
            "X_validation must be two-dimensional."
        )

    if (
        X_train.shape[1]
        != X_validation.shape[1]
    ):
        raise ValueError(
            "Training and validation feature counts differ."
        )

    if not np.isfinite(X_train).all():
        raise ValueError(
            "X_train contains non-finite values."
        )

    if not np.isfinite(
        X_validation
    ).all():
        raise ValueError(
            "X_validation contains non-finite values."
        )

    if (
        training_config[
            "early_stopping_metric"
        ]
        != "validation_loss"
    ):
        raise ValueError(
            "Early stopping must use validation_loss."
        )

    if (
        training_config[
            "class_weight_scope"
        ]
        != "training_only"
    ):
        raise ValueError(
            "Class weights must be fitted using training labels only."
        )

    seed_everything(
        seed=int(model_seed),
        deterministic=True,
    )

    device = resolve_device(
        training_config["device"]
    )

    model = model.to(device)

    class_weights = (
        compute_training_class_weights(
            y_train=y_train,
            number_of_classes=
                number_of_classes,
        )
    )

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(
            class_weights,
            dtype=torch.float32,
            device=device,
        )
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(
            training_config[
                "learning_rate"
            ]
        ),
        weight_decay=float(
            training_config[
                "weight_decay"
            ]
        ),
    )

    batch_size = int(
        training_config["batch_size"]
    )

    num_workers = int(
        training_config["num_workers"]
    )

    pin_memory = (
        device.type == "cuda"
    )

    training_loader = _make_loader(
        X=X_train,
        y=y_train,
        batch_size=batch_size,
        shuffle=True,
        loader_seed=int(loader_seed),
        num_workers=num_workers,
        pin_memory=pin_memory,
        training_loader=True,
    )

    validation_loader = _make_loader(
        X=X_validation,
        y=y_validation,
        batch_size=batch_size,
        shuffle=False,
        loader_seed=int(loader_seed),
        num_workers=num_workers,
        pin_memory=pin_memory,
        training_loader=False,
    )

    maximum_epochs = int(
        training_config[
            "maximum_epochs"
        ]
    )

    patience = int(
        training_config[
            "early_stopping_patience"
        ]
    )

    minimum_delta = float(
        training_config[
            "early_stopping_min_delta"
        ]
    )

    gradient_clip_norm = float(
        training_config[
            "gradient_clip_norm"
        ]
    )

    if maximum_epochs < 1:
        raise ValueError(
            "maximum_epochs must be at least 1."
        )

    if patience < 1:
        raise ValueError(
            "early_stopping_patience must be at least 1."
        )

    best_validation_loss = float(
        "inf"
    )

    best_epoch = 0
    best_state: dict | None = None
    epochs_without_improvement = 0
    stopped_early = False
    history_rows: list[dict] = []

    start_time = time.perf_counter()

    for epoch in range(
        1,
        maximum_epochs + 1,
    ):
        model.train()

        accumulated_training_loss = 0.0
        observed_training_rows = 0

        for features, labels in training_loader:
            features = features.to(
                device,
                non_blocking=True,
            )

            labels = labels.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(features)

            loss = criterion(
                logits,
                labels,
            )

            loss.backward()

            if gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=
                        gradient_clip_norm,
                )

            optimizer.step()

            current_batch_size = int(
                labels.shape[0]
            )

            accumulated_training_loss += (
                float(loss.item())
                * current_batch_size
            )

            observed_training_rows += (
                current_batch_size
            )

        training_loss = (
            accumulated_training_loss
            / observed_training_rows
        )

        (
            validation_loss,
            validation_true,
            validation_predicted,
            _,
        ) = _evaluate_loader(
            model=model,
            loader=validation_loader,
            criterion=criterion,
            device=device,
        )

        metrics = classification_metrics(
            y_true=validation_true,
            y_predicted=
                validation_predicted,
        )

        history_rows.append({
            "epoch": epoch,
            "training_loss":
                float(training_loss),
            "validation_loss":
                float(validation_loss),
            "validation_accuracy":
                metrics["accuracy"],
            "validation_balanced_accuracy":
                metrics[
                    "balanced_accuracy"
                ],
            "validation_macro_f1":
                metrics["macro_f1"],
            "validation_weighted_f1":
                metrics["weighted_f1"],
            "validation_macro_precision":
                metrics[
                    "macro_precision"
                ],
            "validation_macro_recall":
                metrics["macro_recall"],
        })

        improved = (
            validation_loss
            < (
                best_validation_loss
                - minimum_delta
            )
        )

        if improved:
            best_validation_loss = float(
                validation_loss
            )

            best_epoch = int(epoch)

            best_state = copy.deepcopy({
                key: value.detach()
                .cpu()
                .clone()
                for key, value
                in model.state_dict().items()
            })

            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if (
            epochs_without_improvement
            >= patience
        ):
            stopped_early = True
            break

    runtime_seconds = (
        time.perf_counter()
        - start_time
    )

    if best_state is None:
        raise RuntimeError(
            "No valid model checkpoint was produced."
        )

    model.load_state_dict(
        best_state
    )

    model = model.to(device)

    (
        final_validation_loss,
        validation_true,
        validation_predicted,
        _,
    ) = _evaluate_loader(
        model=model,
        loader=validation_loader,
        criterion=criterion,
        device=device,
    )

    final_metrics = classification_metrics(
        y_true=validation_true,
        y_predicted=
            validation_predicted,
    )

    final_metrics[
        "validation_loss"
    ] = float(
        final_validation_loss
    )

    return NeuralTrainingResult(
        model=model,
        best_epoch=best_epoch,
        epochs_completed=len(
            history_rows
        ),
        best_validation_loss=
            best_validation_loss,
        validation_metrics=
            final_metrics,
        class_weights=class_weights,
        history=pd.DataFrame(
            history_rows
        ),
        runtime_seconds=float(
            runtime_seconds
        ),
        device=str(device),
        stopped_early=stopped_early,
    )


def predict_neural_model(
    model: nn.Module,
    X: np.ndarray,
    batch_size: int,
    device: str | torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    resolved_device = torch.device(
        device
    )

    features = np.asarray(
        X,
        dtype=np.float32,
    )

    dummy_labels = np.zeros(
        len(features),
        dtype=np.int64,
    )

    loader = _make_loader(
        X=features,
        y=dummy_labels,
        batch_size=int(batch_size),
        shuffle=False,
        loader_seed=0,
        num_workers=0,
        pin_memory=(
            resolved_device.type
            == "cuda"
        ),
        training_loader=False,
    )

    model = model.to(
        resolved_device
    )

    model.eval()

    predictions: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []

    with torch.inference_mode():
        for batch_features, _ in loader:
            batch_features = (
                batch_features.to(
                    resolved_device,
                    non_blocking=True,
                )
            )

            logits = model(
                batch_features
            )

            probability = torch.softmax(
                logits,
                dim=1,
            )

            predicted = torch.argmax(
                logits,
                dim=1,
            )

            predictions.append(
                predicted.cpu().numpy()
            )

            probabilities.append(
                probability.cpu().numpy()
            )

    return (
        np.concatenate(
            predictions
        ).astype(np.int64),
        np.concatenate(
            probabilities
        ).astype(np.float32),
    )
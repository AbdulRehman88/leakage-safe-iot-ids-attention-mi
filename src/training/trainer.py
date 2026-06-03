import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.models.attention_models import build_model
from src.evaluation.metrics import compute_metrics


def get_device(cfg: dict):
    requested = cfg["project"].get("device", "cuda")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_loader(X, y, batch_size, shuffle):
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    dataset = TensorDataset(X_tensor, y_tensor)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def make_class_weights(y_train, num_classes, device):
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate_model(model, loader, criterion, device, average="macro"):
    model.eval()

    total_loss = 0.0
    all_true = []
    all_pred = []
    all_prob = []

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        total_loss += loss.item() * X_batch.size(0)

        all_true.append(y_batch.cpu().numpy())
        all_pred.append(preds.cpu().numpy())
        all_prob.append(probs.cpu().numpy())

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    y_prob = np.concatenate(all_prob)

    avg_loss = total_loss / len(loader.dataset)
    metrics = compute_metrics(y_true, y_pred, y_prob, average=average)
    metrics["loss"] = avg_loss

    return metrics, y_true, y_pred, y_prob


def train_model(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    variant: str,
    cfg: dict,
    hidden_dim: int,
    seed: int,
):
    device = get_device(cfg)

    input_dim = X_train.shape[1]
    num_classes = int(len(np.unique(y_train)))

    model = build_model(
        variant=variant,
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        dropout=cfg["model"]["dropout"],
    ).to(device)

    batch_size = cfg["model"]["batch_size"]

    train_loader = make_loader(X_train, y_train, batch_size=batch_size, shuffle=True)
    val_loader = make_loader(X_val, y_val, batch_size=batch_size, shuffle=False)
    test_loader = make_loader(X_test, y_test, batch_size=batch_size, shuffle=False)

    class_weights = make_class_weights(y_train, num_classes, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["model"]["learning_rate"],
        weight_decay=cfg["model"]["weight_decay"],
    )

    best_state = None
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    max_epochs = cfg["model"]["epochs"]
    patience = cfg["model"]["early_stopping_patience"]

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_train_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * X_batch.size(0)

        val_metrics, _, _, _ = evaluate_model(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            average=cfg["metrics"]["average"],
        )

        val_loss = val_metrics["loss"]

        min_delta = cfg["model"].get("early_stopping_min_delta", 0.0001)

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    train_metrics, _, _, _ = evaluate_model(
        model, train_loader, criterion, device, average=cfg["metrics"]["average"]
    )

    val_metrics, _, _, _ = evaluate_model(
        model, val_loader, criterion, device, average=cfg["metrics"]["average"]
    )

    test_metrics, y_true, y_pred, y_prob = evaluate_model(
        model, test_loader, criterion, device, average=cfg["metrics"]["average"]
    )

    return {
        "model": model,
        "best_epoch": best_epoch,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }
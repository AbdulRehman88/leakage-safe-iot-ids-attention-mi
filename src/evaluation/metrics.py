import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


def compute_metrics(y_true, y_pred, y_prob=None, average="macro") -> dict:
    results = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "weighted_recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }

    if y_prob is not None:
        try:
            n_classes = len(np.unique(y_true))

            if n_classes < 2:
                results["roc_auc"] = np.nan
            elif n_classes == 2:
                if y_prob.ndim == 2 and y_prob.shape[1] > 1:
                    auc_value = roc_auc_score(y_true, y_prob[:, 1])
                else:
                    auc_value = roc_auc_score(y_true, y_prob)
                results["roc_auc"] = auc_value
            else:
                auc_value = roc_auc_score(
                    y_true,
                    y_prob,
                    multi_class="ovr",
                    average=average,
                )
                results["roc_auc"] = auc_value

        except Exception:
            results["roc_auc"] = np.nan
    else:
        results["roc_auc"] = np.nan

    return results


def compute_confusion_matrix(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import mutual_info_classif


def make_binary_labels(y: pd.Series, normal_values: list) -> pd.Series:
    normal_set = set(str(v).strip().lower() for v in normal_values)
    return y.astype(str).map(lambda v: 0 if str(v).strip().lower() in normal_set else 1)


def clean_dataframe(df: pd.DataFrame, label_col: str, cfg: dict) -> pd.DataFrame:
    df = df.copy()

    if cfg["preprocessing"].get("drop_duplicate_rows", True):
        df = df.drop_duplicates()

    df = df.replace([np.inf, -np.inf], np.nan)

    # Remove fully empty columns
    df = df.dropna(axis=1, how="all")

    # Keep label column even if object/string
    if label_col not in df.columns:
        raise ValueError(f"Label column not found after cleaning: {label_col}")

    return df


def split_features_labels(
    df: pd.DataFrame,
    label_col: str,
    task_mode: str,
    cfg: dict
) -> Tuple[pd.DataFrame, pd.Series, LabelEncoder]:
    df = df.copy()

    y_raw = df[label_col]
    X = df.drop(columns=[label_col])

    # Remove any secondary known label columns to avoid leakage
    leakage_label_cols = [
        "Label", "label", "target",
        "Attack_label", "Attack_type",
        "class1", "class2", "class3"
    ]

    for col in leakage_label_cols:
        if col in X.columns:
            X = X.drop(columns=[col])

    label_encoder = LabelEncoder()

    if task_mode == "binary":
        # Dataset-specific normal labels are preferred.
        # Example:
        # CICIDS normal_labels: [1]
        # Edge normal_labels: ["Normal"]
        # MQTT normal_labels: ["Benign"]
        # X_IIOTID normal_labels: ["Normal"]
        dataset_cfg = cfg.get("current_dataset_cfg", {})

        normal_values = dataset_cfg.get(
            "normal_labels",
            cfg["preprocessing"]["binary_normal_values"]
        )

        y_binary = make_binary_labels(y_raw, normal_values)

        # Safety check: binary task must contain both classes
        if y_binary.nunique() < 2:
            raise ValueError(
                f"Invalid binary conversion. Only one class found after mapping. "
                f"Label column='{label_col}', normal_values={normal_values}. "
                f"Raw labels found={sorted(y_raw.astype(str).unique().tolist())}"
            )

        y = pd.Series(
            label_encoder.fit_transform(y_binary),
            index=y_binary.index
        )

    elif task_mode == "multiclass":
        y = pd.Series(
            label_encoder.fit_transform(y_raw.astype(str)),
            index=y_raw.index
        )

    else:
        raise ValueError(f"Unknown task_mode: {task_mode}")

    return X, y, label_encoder


def remove_high_cardinality_text_columns(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    cfg: dict
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list]:
    max_unique = cfg["preprocessing"]["max_categorical_unique"]
    ratio_limit = cfg["preprocessing"]["high_cardinality_ratio"]

    drop_cols = []

    for col in X_train.columns:
        if X_train[col].dtype == "object":
            n_unique = X_train[col].nunique(dropna=True)
            ratio = n_unique / max(len(X_train), 1)

            if n_unique > max_unique or ratio > ratio_limit:
                drop_cols.append(col)

    X_train = X_train.drop(columns=drop_cols, errors="ignore")
    X_val = X_val.drop(columns=drop_cols, errors="ignore")
    X_test = X_test.drop(columns=drop_cols, errors="ignore")

    return X_train, X_val, X_test, drop_cols


def preprocess_splits(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    cfg: dict
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()

    X_train, X_val, X_test, dropped_text_cols = remove_high_cardinality_text_columns(
        X_train, X_val, X_test, cfg
    )

    categorical_cols = [c for c in X_train.columns if X_train[c].dtype == "object"]
    numeric_cols = [c for c in X_train.columns if c not in categorical_cols]

    # Convert numeric columns safely
    valid_numeric_cols = []
    for col in numeric_cols:
        X_train[col] = pd.to_numeric(X_train[col], errors="coerce")
        X_val[col] = pd.to_numeric(X_val[col], errors="coerce")
        X_test[col] = pd.to_numeric(X_test[col], errors="coerce")

        X_train[col] = X_train[col].replace([np.inf, -np.inf], np.nan)
        X_val[col] = X_val[col].replace([np.inf, -np.inf], np.nan)
        X_test[col] = X_test[col].replace([np.inf, -np.inf], np.nan)

        # Keep only columns that have at least one valid training value
        if X_train[col].notna().sum() > 0:
            valid_numeric_cols.append(col)

    numeric_cols = valid_numeric_cols

    # Numeric imputation
    if numeric_cols:
        num_imputer = SimpleImputer(strategy=cfg["preprocessing"]["missing_strategy"])
        X_train_num = num_imputer.fit_transform(X_train[numeric_cols])
        X_val_num = num_imputer.transform(X_val[numeric_cols])
        X_test_num = num_imputer.transform(X_test[numeric_cols])
    else:
        num_imputer = None
        X_train_num = np.empty((len(X_train), 0), dtype=np.float64)
        X_val_num = np.empty((len(X_val), 0), dtype=np.float64)
        X_test_num = np.empty((len(X_test), 0), dtype=np.float64)

    # Categorical encoding
    valid_categorical_cols = []
    for col in categorical_cols:
        if X_train[col].notna().sum() > 0:
            valid_categorical_cols.append(col)

    categorical_cols = valid_categorical_cols

    if categorical_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")

        X_train_cat_raw = cat_imputer.fit_transform(X_train[categorical_cols].astype(str))
        X_val_cat_raw = cat_imputer.transform(X_val[categorical_cols].astype(str))
        X_test_cat_raw = cat_imputer.transform(X_test[categorical_cols].astype(str))

        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

        X_train_cat = encoder.fit_transform(X_train_cat_raw)
        X_val_cat = encoder.transform(X_val_cat_raw)
        X_test_cat = encoder.transform(X_test_cat_raw)
    else:
        cat_imputer = None
        encoder = None
        X_train_cat = np.empty((len(X_train), 0), dtype=np.float64)
        X_val_cat = np.empty((len(X_val), 0), dtype=np.float64)
        X_test_cat = np.empty((len(X_test), 0), dtype=np.float64)

    # Keep float64 until scaling to avoid float32 overflow
    X_train_all = np.hstack([X_train_num, X_train_cat]).astype(np.float64)
    X_val_all = np.hstack([X_val_num, X_val_cat]).astype(np.float64)
    X_test_all = np.hstack([X_test_num, X_test_cat]).astype(np.float64)

    # Final safety cleaning before scaler
    X_train_all = np.nan_to_num(X_train_all, nan=0.0, posinf=0.0, neginf=0.0)
    X_val_all = np.nan_to_num(X_val_all, nan=0.0, posinf=0.0, neginf=0.0)
    X_test_all = np.nan_to_num(X_test_all, nan=0.0, posinf=0.0, neginf=0.0)

    # Clip extreme values before scaling
    X_train_all = np.clip(X_train_all, -1e12, 1e12)
    X_val_all = np.clip(X_val_all, -1e12, 1e12)
    X_test_all = np.clip(X_test_all, -1e12, 1e12)

    scale_method = cfg["experiment"]["scale_method"].lower()

    if scale_method == "minmax":
        scaler = MinMaxScaler()
    elif scale_method == "standard":
        scaler = StandardScaler()
    else:
        raise ValueError(f"Unknown scale_method: {scale_method}")

    X_train_all = scaler.fit_transform(X_train_all).astype(np.float32)
    X_val_all = scaler.transform(X_val_all).astype(np.float32)
    X_test_all = scaler.transform(X_test_all).astype(np.float32)

    feature_names = numeric_cols + categorical_cols

    artifacts = {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "dropped_text_cols": dropped_text_cols,
        "num_imputer": num_imputer,
        "cat_imputer": cat_imputer,
        "encoder": encoder,
        "scaler": scaler,
        "feature_names": feature_names,
    }

    return X_train_all, X_val_all, X_test_all, artifacts


def apply_mi_feature_selection(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    feature_names: list,
    k: int,
    seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    k = min(k, X_train.shape[1])

    scores = mutual_info_classif(X_train, y_train, random_state=seed)
    selected_idx = np.argsort(scores)[::-1][:k]

    selected_features = [feature_names[i] for i in selected_idx]

    return (
        X_train[:, selected_idx],
        X_val[:, selected_idx],
        X_test[:, selected_idx],
        selected_features,
    )


def make_train_val_test(
    df: pd.DataFrame,
    label_col: str,
    task_mode: str,
    cfg: dict,
    seed: int
):
    df = clean_dataframe(df, label_col, cfg)
    X, y, label_encoder = split_features_labels(df, label_col, task_mode, cfg)

    test_size = cfg["experiment"]["test_size"]
    val_size = cfg["experiment"]["val_size"]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y
    )

    adjusted_val_size = val_size / (1.0 - test_size)

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=adjusted_val_size,
        random_state=seed,
        stratify=y_temp
    )

    X_train_np, X_val_np, X_test_np, artifacts = preprocess_splits(
        X_train, X_val, X_test, cfg
    )

    return {
        "X_train": X_train_np,
        "X_val": X_val_np,
        "X_test": X_test_np,
        "y_train": y_train.to_numpy(),
        "y_val": y_val.to_numpy(),
        "y_test": y_test.to_numpy(),
        "label_encoder": label_encoder,
        "artifacts": artifacts,
    }
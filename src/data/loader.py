from pathlib import Path
import pandas as pd


def load_dataset(cfg: dict, dataset_name: str) -> pd.DataFrame:
    data_dir = Path(cfg["paths"]["data_dir"])
    dataset_cfg = cfg["datasets"][dataset_name]

    file_path = data_dir / dataset_cfg["file"]

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    df = pd.read_csv(file_path, low_memory=False)

    label_col = dataset_cfg["label_column"]
    if label_col not in df.columns:
        raise ValueError(
            f"Label column '{label_col}' not found in {dataset_name}. "
            f"Available columns: {list(df.columns)}"
        )

    return df


def print_dataset_summary(cfg: dict) -> None:
    for dataset_name in cfg["datasets"]:
        df = load_dataset(cfg, dataset_name)
        label_col = cfg["datasets"][dataset_name]["label_column"]

        print("\n" + "=" * 80)
        print(f"Dataset: {dataset_name}")
        print(f"Shape: {df.shape}")
        print(f"Label column: {label_col}")
        print("Columns:")
        print(list(df.columns))
        print("Label distribution:")
        print(df[label_col].value_counts(dropna=False))
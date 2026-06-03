from pathlib import Path
import yaml


def load_config(config_path: str = "configs/config.yaml") -> dict:
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    return cfg


def make_output_dirs(cfg: dict) -> None:
    for key in ["output_dir", "results_dir", "figures_dir", "models_dir", "logs_dir"]:
        path = Path(cfg["paths"][key])
        path.mkdir(parents=True, exist_ok=True)
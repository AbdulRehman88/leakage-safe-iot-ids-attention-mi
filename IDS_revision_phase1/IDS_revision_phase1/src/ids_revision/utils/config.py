from __future__ import annotations

import hashlib
import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


_ENV_PATTERN = re.compile(r"\$\{([^}]+)\}")


def find_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()

    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").exists():
            return candidate

    raise FileNotFoundError(
        "Project root could not be found. Expected pyproject.toml."
    )


def _expand_environment_variables(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _expand_environment_variables(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [_expand_environment_variables(item) for item in value]

    if isinstance(value, str):
        expanded = os.path.expandvars(value)
        unresolved = _ENV_PATTERN.findall(expanded)

        if unresolved:
            raise EnvironmentError(
                "Undefined environment variable(s): "
                + ", ".join(sorted(set(unresolved)))
            )

        return expanded

    return value


def _resolve_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()

    if not path.is_absolute():
        path = project_root / path

    return path.resolve()


def validate_config(config: dict[str, Any]) -> None:
    required_sections = {
        "project",
        "paths",
        "datasets",
        "tasks",
        "splitting",
        "preprocessing",
        "models",
        "ablations",
        "selection",
        "metrics",
        "profiling",
        "reproducibility",
    }

    missing_sections = required_sections - set(config)
    if missing_sections:
        raise KeyError(
            f"Missing configuration sections: {sorted(missing_sections)}"
        )

    seeds = config["project"].get("seeds", [])
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Project seeds must be non-empty and unique.")

    split = config["splitting"]
    fractions = [
        float(split["train_fraction"]),
        float(split["validation_fraction"]),
        float(split["test_fraction"]),
    ]

    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError(
            f"Split fractions must sum to 1.0, received {sum(fractions):.12f}."
        )

    if any(value <= 0 or value >= 1 for value in fractions):
        raise ValueError("Each split fraction must lie strictly between 0 and 1.")

    if split.get("test_used_for_selection", True):
        raise ValueError(
            "Invalid configuration: test data must not be used for selection."
        )

    selection = config["selection"]
    if selection.get("metric") != "validation_macro_f1":
        raise ValueError(
            "Final configuration selection must use validation_macro_f1."
        )

    if not selection.get("evaluate_test_once_after_selection", False):
        raise ValueError(
            "Test evaluation must occur once after validation-only selection."
        )

    supported_tasks = {"binary", "multiclass"}
    tasks = set(config["tasks"])

    if not tasks or not tasks.issubset(supported_tasks):
        raise ValueError(
            f"Tasks must be selected from {sorted(supported_tasks)}."
        )

    datasets = config["datasets"]
    if not datasets:
        raise ValueError("At least one dataset must be configured.")

    for dataset_name, dataset_cfg in datasets.items():
        required_dataset_fields = {
            "file",
            "sha256",
            "label_column",
            "normal_labels",
        }

        missing = required_dataset_fields - set(dataset_cfg)
        if missing:
            raise KeyError(
                f"{dataset_name} is missing fields: {sorted(missing)}"
            )

        digest = str(dataset_cfg["sha256"]).lower()
        if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise ValueError(
                f"{dataset_name} has an invalid SHA-256 digest."
            )

    neural_variants = config["models"].get("neural_variants", [])
    expected_variants = {
        "MLP",
        "SHAT",
        "SHAT_MI",
        "SHAT_CA",
        "SHAT_CA_MI",
    }

    if set(neural_variants) != expected_variants:
        raise ValueError(
            "Neural variants must contain exactly: "
            + ", ".join(sorted(expected_variants))
        )

    mi_values = config["ablations"].get("mi_top_k_values", [])
    hidden_values = config["ablations"].get("hidden_dim_values", [])

    if not mi_values or any(int(value) <= 0 for value in mi_values):
        raise ValueError("MI top-k values must be positive integers.")

    if not hidden_values or any(int(value) <= 0 for value in hidden_values):
        raise ValueError("Hidden dimensions must be positive integers.")


def load_config(
    config_path: str | Path = "configs/config.local.yaml",
) -> dict[str, Any]:
    project_root = find_project_root()
    path = Path(config_path)

    if not path.is_absolute():
        path = project_root / path

    path = path.resolve()

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)

    if not isinstance(loaded, dict):
        raise TypeError("The YAML root must be a dictionary.")

    config = _expand_environment_variables(deepcopy(loaded))
    validate_config(config)

    config["_meta"] = {
        "project_root": str(project_root),
        "config_path": str(path),
    }

    resolved_paths = {}
    for key, value in config["paths"].items():
        resolved_paths[key] = str(_resolve_path(project_root, value))

    config["paths"] = resolved_paths

    data_dir = Path(config["paths"]["data_dir"])

    for dataset_name, dataset_cfg in config["datasets"].items():
        dataset_cfg["resolved_path"] = str(
            (data_dir / dataset_cfg["file"]).resolve()
        )

    return config


def config_digest(config: dict[str, Any]) -> str:
    payload = deepcopy(config)
    payload.pop("_meta", None)

    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")

    return hashlib.sha256(serialized).hexdigest()


def save_resolved_config(
    config: dict[str, Any],
    output_path: str | Path | None = None,
) -> Path:
    project_root = Path(config["_meta"]["project_root"])

    if output_path is None:
        output_path = (
            project_root
            / "artifacts"
            / "manifests"
            / "resolved_config.json"
        )
    else:
        output_path = _resolve_path(project_root, output_path)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = deepcopy(config)
    payload["_meta"]["config_sha256"] = config_digest(config)

    output_path.write_text(
        json.dumps(payload, indent=2, default=str),
        encoding="utf-8",
    )

    return output_path


def get_dataset_path(
    config: dict[str, Any],
    dataset_name: str,
) -> Path:
    if dataset_name not in config["datasets"]:
        raise KeyError(
            f"Unknown dataset '{dataset_name}'. "
            f"Available: {sorted(config['datasets'])}"
        )

    return Path(config["datasets"][dataset_name]["resolved_path"])


def get_output_path(
    config: dict[str, Any],
    *parts: str,
    create_parent: bool = True,
) -> Path:
    path = Path(config["paths"]["output_dir"]).joinpath(*parts)

    if create_parent:
        path.parent.mkdir(parents=True, exist_ok=True)

    return path


def get_artifact_path(
    config: dict[str, Any],
    *parts: str,
    create_parent: bool = True,
) -> Path:
    path = Path(config["paths"]["artifact_dir"]).joinpath(*parts)

    if create_parent:
        path.parent.mkdir(parents=True, exist_ok=True)

    return path
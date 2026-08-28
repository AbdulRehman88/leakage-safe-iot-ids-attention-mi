from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ids_revision.utils.config import load_config


JOBS = [
    ("CICIDS", "binary"),
    ("CICIDS", "multiclass"),
    ("X_IIOTID", "binary"),
    ("X_IIOTID", "multiclass"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run all remaining validation searches and "
            "validation-only selections sequentially."
        )
    )
    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def selection_is_complete(
    config: dict[str, Any],
    dataset: str,
    task: str,
) -> bool:
    policy = config["selection"]["primary_policy"]
    seed = int(config["selection"]["development_seed"])

    path = (
        Path(config["paths"]["output_dir"])
        / "selection"
        / "neural"
        / policy
        / dataset
        / task
        / f"development_seed_{seed}"
        / "selection_manifest.json"
    )

    if not path.exists():
        return False

    try:
        manifest = json.loads(
            path.read_text(encoding="utf-8")
        )
    except Exception:
        return False

    return (
        int(
            manifest.get(
                "selected_configuration_count",
                0,
            )
        )
        == 5
        and not bool(
            manifest.get(
                "test_metrics_computed",
                True,
            )
        )
    )


def run_command(
    command: list[str],
    project_root: Path,
    log_file,
) -> int:
    command_text = " ".join(command)

    header = (
        f"\n{'=' * 80}\n"
        f"[{utc_now()}]\n"
        f"{command_text}\n"
        f"{'=' * 80}\n"
    )

    print(header, flush=True)
    log_file.write(header)
    log_file.flush()

    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"

    process = subprocess.Popen(
        command,
        cwd=project_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=environment,
    )

    assert process.stdout is not None

    for line in process.stdout:
        print(line, end="", flush=True)
        log_file.write(line)
        log_file.flush()

    return int(process.wait())


def save_status(
    path: Path,
    records: list[dict[str, Any]],
    running: dict[str, str] | None,
) -> None:
    completed = sum(
        record["status"] in {
            "completed",
            "already_complete",
        }
        for record in records
    )

    failed = sum(
        record["status"] == "failed"
        for record in records
    )

    payload = {
        "updated_utc": utc_now(),
        "total_jobs": len(JOBS),
        "completed_jobs": completed,
        "failed_jobs": failed,
        "currently_running": running,
        "jobs": records,
    }

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    project_root = Path(
        config["_meta"]["project_root"]
    )

    seed = int(
        config["selection"]["development_seed"]
    )

    log_directory = (
        Path(config["paths"]["output_dir"])
        / "logs"
    )
    log_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_path = (
        log_directory
        / "remaining_validation_pipeline.log"
    )

    status_path = (
        Path(config["paths"]["output_dir"])
        / "validation_search"
        / "remaining_pipeline_status.json"
    )

    records: list[dict[str, Any]] = []

    with log_path.open(
        "a",
        encoding="utf-8",
    ) as log_file:
        for dataset, task in JOBS:
            if selection_is_complete(
                config=config,
                dataset=dataset,
                task=task,
            ):
                record = {
                    "dataset": dataset,
                    "task": task,
                    "status": "already_complete",
                    "completed_utc": utc_now(),
                }

                records.append(record)

                print(
                    f"[skip] {dataset}/{task} is complete.",
                    flush=True,
                )

                save_status(
                    path=status_path,
                    records=records,
                    running=None,
                )
                continue

            running = {
                "dataset": dataset,
                "task": task,
                "stage": "validation_search",
            }

            save_status(
                path=status_path,
                records=records,
                running=running,
            )

            search_command = [
                sys.executable,
                "-u",
                "scripts/08_run_neural_validation_search.py",
                "--config",
                args.config,
                "--dataset",
                dataset,
                "--task",
                task,
                "--seed",
                str(seed),
            ]

            search_return_code = run_command(
                command=search_command,
                project_root=project_root,
                log_file=log_file,
            )

            if search_return_code != 0:
                records.append({
                    "dataset": dataset,
                    "task": task,
                    "status": "failed",
                    "failed_stage": "validation_search",
                    "return_code": search_return_code,
                    "completed_utc": utc_now(),
                })

                save_status(
                    path=status_path,
                    records=records,
                    running=None,
                )
                continue

            save_status(
                path=status_path,
                records=records,
                running={
                    "dataset": dataset,
                    "task": task,
                    "stage": "configuration_selection",
                },
            )

            selection_command = [
                sys.executable,
                "-u",
                "scripts/09_select_neural_configurations.py",
                "--config",
                args.config,
                "--dataset",
                dataset,
                "--task",
                task,
            ]

            selection_return_code = run_command(
                command=selection_command,
                project_root=project_root,
                log_file=log_file,
            )

            status = (
                "completed"
                if selection_return_code == 0
                else "failed"
            )

            records.append({
                "dataset": dataset,
                "task": task,
                "status": status,
                "failed_stage": (
                    ""
                    if status == "completed"
                    else "configuration_selection"
                ),
                "return_code":
                    selection_return_code,
                "completed_utc": utc_now(),
            })

            save_status(
                path=status_path,
                records=records,
                running=None,
            )

    failed = [
        record
        for record in records
        if record["status"] == "failed"
    ]

    print(f"\nLog: {log_path}")
    print(f"Status: {status_path}")
    print(
        f"Completed: {len(records) - len(failed)}/"
        f"{len(JOBS)}"
    )
    print(f"Failed: {len(failed)}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
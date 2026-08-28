from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t

from ids_revision.utils.config import load_config


METRICS = [
    "test_macro_f1",
    "test_balanced_accuracy",
]

# Positive differences favor the first model.
PLANNED_CONTRASTS = [
    (
        "SHAT_vs_MLP",
        "SHAT",
        "MLP",
        "Effect of SHAT relative to the MLP backbone",
    ),
    (
        "SHAT_MI_vs_SHAT",
        "SHAT+MI",
        "SHAT",
        "Effect of MI feature selection without CA",
    ),
    (
        "SHAT_CA_vs_SHAT",
        "SHAT+CA",
        "SHAT",
        "Effect of channel attention without MI",
    ),
    (
        "SHAT_CA_MI_vs_SHAT_CA",
        "SHAT+CA+MI",
        "SHAT+CA",
        "Effect of MI feature selection with CA",
    ),
    (
        "SHAT_CA_MI_vs_SHAT_MI",
        "SHAT+CA+MI",
        "SHAT+MI",
        "Effect of channel attention with MI",
    ),
    (
        "RandomForest_vs_MLP",
        "RandomForest",
        "MLP",
        "Random Forest relative to the neural backbone",
    ),
    (
        "XGBoost_vs_MLP",
        "XGBoost",
        "MLP",
        "XGBoost relative to the neural backbone",
    ),
    (
        "SHAT_CA_MI_vs_RandomForest",
        "SHAT+CA+MI",
        "RandomForest",
        "Full attention variant relative to Random Forest",
    ),
    (
        "SHAT_CA_MI_vs_XGBoost",
        "SHAT+CA+MI",
        "XGBoost",
        "Full attention variant relative to XGBoost",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run pre-specified paired statistical comparisons "
            "across the five locked final-evaluation seeds."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )

    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def verify_lock(
    manifest: dict[str, Any],
) -> str:
    expected_digest = str(
        manifest["lock_sha256"]
    )

    core_manifest = {
        key: value
        for key, value in manifest.items()
        if key not in {
            "generated_utc",
            "lock_sha256",
        }
    }

    payload = json.dumps(
        core_manifest,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    actual_digest = hashlib.sha256(
        payload
    ).hexdigest()

    if actual_digest != expected_digest:
        raise RuntimeError(
            "Locked configuration manifest digest mismatch."
        )

    if bool(
        manifest.get(
            "test_metrics_used_for_selection",
            True,
        )
    ):
        raise RuntimeError(
            "The configuration lock indicates test-informed "
            "selection."
        )

    return actual_digest


def exact_sign_flip_pvalue(
    differences: np.ndarray,
) -> float:
    """
    Exact two-sided paired randomization test.

    Under the null hypothesis, the sign of every paired
    difference is exchangeable. With five pairs, all 2^5=32
    sign assignments are evaluated exactly.
    """
    values = np.asarray(
        differences,
        dtype=np.float64,
    )

    if values.ndim != 1:
        raise ValueError(
            "Paired differences must be one-dimensional."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Paired differences contain non-finite values."
        )

    if np.allclose(
        values,
        0.0,
        rtol=0.0,
        atol=1e-15,
    ):
        return 1.0

    observed = abs(
        float(np.mean(values))
    )

    permutation_statistics = []

    for signs in itertools.product(
        (-1.0, 1.0),
        repeat=len(values),
    ):
        sign_array = np.asarray(
            signs,
            dtype=np.float64,
        )

        statistic = abs(
            float(
                np.mean(
                    values * sign_array
                )
            )
        )

        permutation_statistics.append(
            statistic
        )

    permutation_statistics = np.asarray(
        permutation_statistics,
        dtype=np.float64,
    )

    tolerance = 1e-15

    return float(
        np.mean(
            permutation_statistics
            >= observed - tolerance
        )
    )


def paired_rank_biserial(
    differences: np.ndarray,
) -> float:
    values = np.asarray(
        differences,
        dtype=np.float64,
    )

    nonzero = values[
        ~np.isclose(
            values,
            0.0,
            rtol=0.0,
            atol=1e-15,
        )
    ]

    if len(nonzero) == 0:
        return 0.0

    ranks = rankdata(
        np.abs(nonzero),
        method="average",
    )

    positive_rank_sum = float(
        ranks[nonzero > 0].sum()
    )

    negative_rank_sum = float(
        ranks[nonzero < 0].sum()
    )

    denominator = (
        positive_rank_sum
        + negative_rank_sum
    )

    if denominator == 0:
        return 0.0

    return float(
        (
            positive_rank_sum
            - negative_rank_sum
        )
        / denominator
    )


def holm_adjust(
    p_values: pd.Series,
) -> pd.Series:
    values = pd.to_numeric(
        p_values,
        errors="raise",
    ).to_numpy(dtype=np.float64)

    number_of_tests = len(values)

    order = np.argsort(
        values,
        kind="stable",
    )

    ordered_values = values[order]

    adjusted_ordered = np.empty(
        number_of_tests,
        dtype=np.float64,
    )

    running_maximum = 0.0

    for rank_position, p_value in enumerate(
        ordered_values
    ):
        multiplier = (
            number_of_tests
            - rank_position
        )

        adjusted = min(
            1.0,
            multiplier * p_value,
        )

        running_maximum = max(
            running_maximum,
            adjusted,
        )

        adjusted_ordered[
            rank_position
        ] = running_maximum

    adjusted = np.empty(
        number_of_tests,
        dtype=np.float64,
    )

    adjusted[order] = adjusted_ordered

    return pd.Series(
        adjusted,
        index=p_values.index,
        dtype=np.float64,
    )


def paired_statistics(
    model_a_values: np.ndarray,
    model_b_values: np.ndarray,
) -> dict[str, Any]:
    model_a = np.asarray(
        model_a_values,
        dtype=np.float64,
    )

    model_b = np.asarray(
        model_b_values,
        dtype=np.float64,
    )

    if model_a.shape != model_b.shape:
        raise ValueError(
            "Paired model vectors have different shapes."
        )

    differences = model_a - model_b
    count = len(differences)

    if count < 2:
        raise ValueError(
            "At least two paired observations are required."
        )

    mean_difference = float(
        np.mean(differences)
    )

    standard_deviation = float(
        np.std(
            differences,
            ddof=1,
        )
    )

    standard_error = (
        standard_deviation
        / np.sqrt(count)
    )

    critical_value = float(
        t.ppf(
            0.975,
            df=count - 1,
        )
    )

    margin = (
        critical_value
        * standard_error
    )

    if standard_deviation > 0:
        cohen_dz: float | None = float(
            mean_difference
            / standard_deviation
        )
    else:
        cohen_dz = None

    wins = int(
        np.sum(
            differences > 1e-15
        )
    )

    losses = int(
        np.sum(
            differences < -1e-15
        )
    )

    ties = int(
        count - wins - losses
    )

    return {
        "pair_count": count,
        "model_a_mean": float(
            np.mean(model_a)
        ),
        "model_b_mean": float(
            np.mean(model_b)
        ),
        "mean_difference":
            mean_difference,
        "difference_std":
            standard_deviation,
        "median_difference":
            float(
                np.median(differences)
            ),
        "minimum_difference":
            float(
                np.min(differences)
            ),
        "maximum_difference":
            float(
                np.max(differences)
            ),
        "difference_ci95_lower":
            float(
                mean_difference
                - margin
            ),
        "difference_ci95_upper":
            float(
                mean_difference
                + margin
            ),
        "cohen_dz": cohen_dz,
        "rank_biserial_correlation":
            paired_rank_biserial(
                differences
            ),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_fraction":
            float(wins / count),
        "exact_sign_flip_p":
            exact_sign_flip_pvalue(
                differences
            ),
        "differences": differences,
    }


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    lock_path = (
        Path(config["paths"]["artifact_dir"])
        / "manifests"
        / "locked_final_configurations.json"
    )

    audit_path = (
        Path(config["paths"]["output_dir"])
        / "audits"
        / "final_evaluation_integrity_summary.json"
    )

    if not lock_path.exists():
        raise FileNotFoundError(
            f"Missing configuration lock: {lock_path}"
        )

    if not audit_path.exists():
        raise FileNotFoundError(
            f"Missing final integrity audit: {audit_path}"
        )

    lock_manifest = json.loads(
        lock_path.read_text(
            encoding="utf-8"
        )
    )

    lock_digest = verify_lock(
        lock_manifest
    )

    audit = json.loads(
        audit_path.read_text(
            encoding="utf-8"
        )
    )

    if not bool(
        audit.get(
            "all_passed",
            False,
        )
    ):
        raise RuntimeError(
            "Final-evaluation integrity audit did not pass."
        )

    if int(
        audit.get(
            "passed_runs",
            0,
        )
    ) != 280:
        raise RuntimeError(
            "Expected 280 integrity-verified runs."
        )

    results_path = (
        Path(config["paths"]["output_dir"])
        / "final_evaluation"
        / lock_digest[:16]
        / "final_run_summary.csv"
    )

    if not results_path.exists():
        raise FileNotFoundError(
            f"Missing final results: {results_path}"
        )

    results = pd.read_csv(
        results_path
    )

    if len(results) != 280:
        raise RuntimeError(
            f"Expected 280 runs, received {len(results)}."
        )

    expected_seeds = sorted(
        int(value)
        for value in lock_manifest[
            "final_seeds"
        ]
    )

    comparison_rows: list[
        dict[str, Any]
    ] = []

    difference_rows: list[
        dict[str, Any]
    ] = []

    datasets = list(
        config["datasets"]
    )

    tasks = list(
        config["tasks"]
    )

    for dataset_name in datasets:
        for task_mode in tasks:
            task_results = results.loc[
                results["dataset"].eq(
                    dataset_name
                )
                & results["task_mode"].eq(
                    task_mode
                )
            ].copy()

            for metric_name in METRICS:
                for (
                    contrast_name,
                    model_a,
                    model_b,
                    interpretation,
                ) in PLANNED_CONTRASTS:
                    model_a_frame = (
                        task_results.loc[
                            task_results[
                                "model_name"
                            ].eq(model_a),
                            ["seed", metric_name],
                        ]
                        .rename(
                            columns={
                                metric_name:
                                    "model_a_value"
                            }
                        )
                    )

                    model_b_frame = (
                        task_results.loc[
                            task_results[
                                "model_name"
                            ].eq(model_b),
                            ["seed", metric_name],
                        ]
                        .rename(
                            columns={
                                metric_name:
                                    "model_b_value"
                            }
                        )
                    )

                    paired = model_a_frame.merge(
                        model_b_frame,
                        on="seed",
                        how="inner",
                        validate="one_to_one",
                    ).sort_values(
                        "seed",
                        kind="stable",
                    )

                    observed_seeds = [
                        int(value)
                        for value in paired[
                            "seed"
                        ]
                    ]

                    if observed_seeds != expected_seeds:
                        raise RuntimeError(
                            f"{dataset_name}/{task_mode}/"
                            f"{contrast_name}/{metric_name}: "
                            "paired seed mismatch."
                        )

                    statistics = paired_statistics(
                        model_a_values=paired[
                            "model_a_value"
                        ].to_numpy(),
                        model_b_values=paired[
                            "model_b_value"
                        ].to_numpy(),
                    )

                    comparison_rows.append({
                        "dataset":
                            dataset_name,
                        "task_mode":
                            task_mode,
                        "metric":
                            metric_name,
                        "contrast":
                            contrast_name,
                        "model_a":
                            model_a,
                        "model_b":
                            model_b,
                        "direction_definition":
                            "model_a_minus_model_b",
                        "interpretation":
                            interpretation,
                        **{
                            key: value
                            for key, value
                            in statistics.items()
                            if key != "differences"
                        },
                    })

                    for (
                        seed,
                        model_a_value,
                        model_b_value,
                        difference,
                    ) in zip(
                        paired["seed"],
                        paired[
                            "model_a_value"
                        ],
                        paired[
                            "model_b_value"
                        ],
                        statistics[
                            "differences"
                        ],
                    ):
                        difference_rows.append({
                            "dataset":
                                dataset_name,
                            "task_mode":
                                task_mode,
                            "metric":
                                metric_name,
                            "contrast":
                                contrast_name,
                            "model_a":
                                model_a,
                            "model_b":
                                model_b,
                            "seed":
                                int(seed),
                            "model_a_value":
                                float(
                                    model_a_value
                                ),
                            "model_b_value":
                                float(
                                    model_b_value
                                ),
                            "difference":
                                float(
                                    difference
                                ),
                        })

    comparisons = pd.DataFrame(
        comparison_rows
    )

    comparisons[
        "holm_adjusted_p"
    ] = (
        comparisons.groupby(
            [
                "dataset",
                "task_mode",
                "metric",
            ],
            group_keys=False,
        )["exact_sign_flip_p"]
        .apply(holm_adjust)
    )

    comparisons[
        "nominal_p_below_0_05"
    ] = (
        comparisons[
            "exact_sign_flip_p"
        ]
        < 0.05
    )

    comparisons[
        "holm_reject_0_05"
    ] = (
        comparisons[
            "holm_adjusted_p"
        ]
        < 0.05
    )

    comparisons[
        "direction"
    ] = np.where(
        comparisons[
            "mean_difference"
        ] > 0,
        "favors_model_a",
        np.where(
            comparisons[
                "mean_difference"
            ] < 0,
            "favors_model_b",
            "tie",
        ),
    )

    comparisons = comparisons.sort_values(
        [
            "dataset",
            "task_mode",
            "metric",
            "contrast",
        ],
        kind="stable",
    ).reset_index(drop=True)

    paired_differences = pd.DataFrame(
        difference_rows
    ).sort_values(
        [
            "dataset",
            "task_mode",
            "metric",
            "contrast",
            "seed",
        ],
        kind="stable",
    ).reset_index(drop=True)

    output_directory = (
        Path(config["paths"]["output_dir"])
        / "final_results"
        / lock_digest[:16]
        / "statistical_analysis"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparisons_path = (
        output_directory
        / "planned_paired_comparisons.csv"
    )

    differences_path = (
        output_directory
        / "paired_seed_differences.csv"
    )

    manifest_path = (
        output_directory
        / "statistical_analysis_manifest.json"
    )

    comparisons.to_csv(
        comparisons_path,
        index=False,
    )

    paired_differences.to_csv(
        differences_path,
        index=False,
    )

    minimum_attainable_p = (
        2.0
        / (
            2 ** len(expected_seeds)
        )
    )

    report = {
        "generated_utc":
            utc_now(),
        "lock_sha256":
            lock_digest,
        "source_results_path":
            str(results_path),
        "source_results_sha256":
            sha256_file(
                results_path
            ),
        "integrity_audit_path":
            str(audit_path),
        "paired_seeds":
            expected_seeds,
        "pair_count":
            len(expected_seeds),
        "metrics":
            METRICS,
        "planned_contrast_count":
            len(PLANNED_CONTRASTS),
        "comparison_row_count":
            len(comparisons),
        "test":
            "exact two-sided paired sign-flip randomization test",
        "multiple_testing":
            (
                "Holm correction across the nine planned "
                "contrasts within each dataset-task-metric family"
            ),
        "minimum_attainable_two_sided_p_with_five_pairs":
            minimum_attainable_p,
        "interpretive_constraint":
            (
                "With five paired seeds, the smallest attainable "
                "exact two-sided p-value is 0.0625; therefore, "
                "effect sizes, paired differences, and directional "
                "consistency must accompany inferential results."
            ),
        "nominal_rejections_0_05":
            int(
                comparisons[
                    "nominal_p_below_0_05"
                ].sum()
            ),
        "holm_rejections_0_05":
            int(
                comparisons[
                    "holm_reject_0_05"
                ].sum()
            ),
        "comparisons_path":
            str(comparisons_path),
        "paired_differences_path":
            str(differences_path),
        "all_checks_passed":
            True,
    }

    manifest_path.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    strongest = (
        comparisons.loc[
            comparisons[
                "metric"
            ].eq("test_macro_f1")
        ]
        .assign(
            absolute_mean_difference=lambda frame:
                frame[
                    "mean_difference"
                ].abs()
        )
        .sort_values(
            "absolute_mean_difference",
            ascending=False,
            kind="stable",
        )
        .head(12)
    )

    print(
        "\nLargest planned macro-F1 differences:\n"
    )

    print(
        strongest[
            [
                "dataset",
                "task_mode",
                "contrast",
                "mean_difference",
                "wins",
                "ties",
                "losses",
                "exact_sign_flip_p",
                "holm_adjusted_p",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nExact paired comparisons: "
        f"{len(comparisons)}"
    )

    print(
        "Minimum attainable two-sided exact p-value: "
        f"{minimum_attainable_p:.4f}"
    )

    print(
        "Nominal p<0.05: "
        f"{report['nominal_rejections_0_05']}"
    )

    print(
        "Holm-adjusted p<0.05: "
        f"{report['holm_rejections_0_05']}"
    )

    print(f"Saved: {comparisons_path}")
    print(f"Saved: {differences_path}")
    print(f"Saved: {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
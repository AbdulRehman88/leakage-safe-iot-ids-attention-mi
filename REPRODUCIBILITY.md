# Reproducibility Guide

This repository provides the software, configuration, audit records, locked experimental evidence, and publication artifacts for:

**Leakage-Safe Evaluation of Lightweight Attention and Mutual-Information Feature Selection for IoT and IIoT Intrusion Detection**

The implementation used for the published study is located at:

`IDS_revision_phase1/IDS_revision_phase1/`

All commands below should be executed from that directory unless stated otherwise.

## 1. Reproducibility scope

The evaluation pipeline begins from four prepared study-input CSV files and reproduces the complete experimental workflow from those inputs onward, including exact-row duplicate removal, label-free effective-feature fingerprint grouping, group-contained train/validation/test partitioning, train-only preprocessing and mutual-information feature selection, validation-only model selection, locked held-out evaluation, five-seed aggregation, sensitivity analysis, statistical comparisons, diagnostics, controlled efficiency measurements, and publication figures.

The repository does not contain a separate procedure for reconstructing the four prepared study-input CSVs from the complete upstream raw datasets. Therefore, the exact SHA-256-verified CSV files listed below define the reproducibility boundary of this software package. The datasets are not redistributed here; users remain responsible for the respective dataset licenses and access conditions.

## 2. Required study inputs

| Dataset | Required filename | SHA-256 | Input rows | Rows after exact-row deduplication |
|---|---|---|---:|---:|
| CICIDS | `CICIDS.csv` | `506ba82539eef380c4b687be70210d77a969ad91add1883f39637bd9ad85328c` | 9,919 | 7,431 |
| Edge-IIoTset | `Edge_Dataset.csv` | `e7921b8df1acc7db7c179000a8b9d893741ab3efe14576d3d5be516c45ea2539` | 88,951 | 88,951 |
| MQTT-IoT-IDS2020 | `MQTT_IOT_IDS2020.csv` | `80fd3ad4a3c4a95bd239150b1aef2bc457b86dd5dcdc468413e46b9548da9da4` | 47,846 | 19,963 |
| X-IIoTID | `X-IIOTID dataset.csv` | `619278b247e17966c6fd4d11cb17ca4702e04c321309bd19f271f6f5a6d15123` | 423,647 | 423,162 |

The initialization stage verifies these SHA-256 values before execution proceeds.

### Dataset-integrity interpretation

Exact duplicate removal intentionally changes empirical record frequencies when repeated observations are present, particularly for CICIDS and MQTT-IoT-IDS2020. Reported results therefore characterize discrimination on the post-clean, group-contained benchmark artifacts rather than preserving occurrence frequencies or class prevalence of the complete source-traffic populations.

Group-contained partitioning keeps records sharing an identical effective-feature profile within one partition. This reduces duplicate-driven leakage while making the evaluation explicitly conditional on this leakage-control policy.

## 3. Tested software environment

The released results were produced with:

- Python 3.11.9
- NumPy 2.4.6
- pandas 3.0.3
- scikit-learn 1.8.0
- SciPy 1.17.1
- PyTorch 2.5.1+cu121
- XGBoost 3.2.0
- PyYAML 6.0.3
- joblib 1.5.3
- psutil 7.2.2
- matplotlib 3.10.9

The corresponding pinned dependency file is `requirements-reproducibility.txt`. Controlled GPU measurements used an NVIDIA GeForce RTX 3090 Ti with the CUDA 12.1 runtime reported by PyTorch. Hardware-dependent latency and memory values are not expected to match numerically on different hardware.

## 4. Environment setup

From PowerShell:

```powershell
git clone https://github.com/AbdulRehman88/leakage-safe-iot-ids-attention-mi.git
cd leakage-safe-iot-ids-attention-mi
cd IDS_revision_phase1\IDS_revision_phase1
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-reproducibility.txt
python -m pip install -e .
```

The installed package should resolve from `src/ids_revision/`.

## 5. Configure local paths

Create the local runtime configuration from the checked-in canonical template:

```powershell
Copy-Item "configs\config.example.yaml" "configs\config.local.yaml"
```

Define the local dataset and repository paths:

```powershell
$env:IDS_DATA_DIR="D:\path\to\study_inputs"
$env:IDS_LEGACY_PROJECT_DIR="D:\path\to\repository"
```

Absolute Windows paths in archived manifests are provenance records and are not required runtime paths.

## 6. Verify the study inputs and initialize

After creating `config.local.yaml`, run:

```powershell
python scripts/00_initialize_revision_project.py --data-dir "$env:IDS_DATA_DIR" --legacy-project-dir "$env:IDS_LEGACY_PROJECT_DIR"
```

Do not use `--force` for publication reproduction. Initialization verifies all four input hashes and creates required directories.

## 7. Dataset-integrity audit

```powershell
python scripts/01_audit_dataset_integrity.py --data-dir "$env:IDS_DATA_DIR" --output-dir "outputs\integrity_audit"
python scripts/02_verify_mqtt_conflicts_exact.py --data-file "$env:IDS_DATA_DIR\MQTT_IOT_IDS2020.csv"
```

## 8. Partition generation

```powershell
python scripts/03_generate_split_registries.py
```

The study uses train/validation/test fractions 0.70/0.10/0.20 and seeds `42, 123, 2024, 3407, 7777`. The primary policy is `group_contained_identical_features`. A conflicting-label-group exclusion policy is evaluated as a sensitivity analysis where applicable.

## 9. Train-only preprocessing

```powershell
python scripts/04_audit_train_only_feature_schema.py
python scripts/05_lock_feature_schemas.py
python scripts/06_validate_all_preprocessing.py
python scripts/07_generate_mi_rankings.py
```

Expected final feature dimensions are CICIDS 76, Edge-IIoTset 54, MQTT-IoT-IDS2020 32, and X-IIoTID 61. The preprocessing audit should report **60/60 registries passed**. All fitted preprocessing operations are learned from training data only.

## 10. Neural model selection

The evaluated neural variants are MLP, SHAT, SHAT+MI, SHAT+CA, and SHAT+CA+MI. Validation search uses development seed 42.

```powershell
$datasets = @("CICIDS","Edge","MQTT","X_IIOTID")
$tasks = @("binary","multiclass")
foreach ($dataset in $datasets) {
    foreach ($task in $tasks) {
        python scripts/08_run_neural_validation_search.py --dataset $dataset --task $task --seed 42
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        python scripts/09_select_neural_configurations.py --dataset $dataset --task $task --seed 42
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
```

Selection uses validation macro-F1 with deterministic tie handling. The held-out test partition is not used for model selection.

## 11. Classical baseline selection

The classical baselines are Random Forest and XGBoost.

```powershell
python scripts/13_run_all_classical_validation_pipeline.py
```

## 12. Lock final configurations

```powershell
python scripts/14_lock_final_configurations.py
```

Released primary configuration lock:

`bd7c9181e817f3f2e191145019b4e3c3079bea415d20cb6288c4dfcb772eaf30`

The lock contains **56 configurations = 4 datasets × 2 tasks × 7 models**.

## 13. Five-seed held-out evaluation

```powershell
python scripts/15_run_final_five_seed_evaluation.py
python scripts/16_audit_final_evaluation.py
python scripts/17_aggregate_final_results.py
```

Expected counts are **280 held-out evaluations** and **56 dataset/task/model aggregate groups**.

## 14. Statistical comparisons

```powershell
python scripts/18_run_statistical_comparisons.py
```

The released analysis contains 144 prespecified paired comparisons using exact two-sided paired sign-flip tests over five paired seeds with Holm correction within comparison families. The minimum attainable two-sided exact p-value is 0.0625. The released evidence contains 0 nominal p<0.05 comparisons and 0 Holm-adjusted rejections; model rankings are therefore interpreted descriptively.

## 15. Conflicting-group sensitivity analysis

```powershell
python scripts/19_lock_conflict_sensitivity_configurations.py
python scripts/20_run_conflict_sensitivity_evaluation.py
python scripts/21_audit_conflict_sensitivity_evaluation.py
python scripts/22_aggregate_conflict_sensitivity_results.py
```

Released sensitivity lock:

`3b005ee5b128f0ab8443edff36e84b1426aa7038cd91f7a6953b51e8fcecd286`

Expected sensitivity evaluation count: **140 runs**. No sensitivity-specific retuning is performed.

## 16. Additional diagnostics

```powershell
python scripts/23_generate_classwise_diagnostics.py
python scripts/24_generate_mi_stability_diagnostics.py
python scripts/25_generate_matched_validation_ablation.py
python scripts/26_generate_efficiency_diagnostics.py
```

These stages operate on completed experimental evidence and do not reopen model selection.

## 17. Controlled CPU efficiency evaluation

```powershell
python scripts/27_run_controlled_cpu_benchmark.py
python scripts/28_audit_controlled_cpu_benchmark.py
```

Released CPU benchmark ID: `ac3ee6eedf8f9a59`.

The benchmark uses deterministic synthetic transformed inputs and performs no model training, hyperparameter selection, test-data access, or held-out test inference.

## 18. Controlled GPU and memory evaluation

```powershell
python scripts/38_run_controlled_gpu_and_memory_benchmark.py
python scripts/39_audit_controlled_gpu_and_memory_benchmark.py
```

Released GPU/memory benchmark ID: `157ef235b71e7d7f`.

GPU latency covers the five PyTorch neural model families, while CPU working-set memory covers all seven models. These are controlled model-level measurements, not complete IDS deployment measurements. They exclude traffic capture, feature extraction, preprocessing, storage/network I/O, alerting, system integration, energy consumption, and constrained-device execution.

## 19. Evidence locking

```powershell
python scripts/29_lock_revision_evidence.py
```

The released evidence contains 280 primary held-out evaluations, 140 sensitivity evaluations, 400 neural validation candidates, 56 primary aggregate groups, 28 sensitivity aggregate groups, and 144 statistical comparisons.

## 20. Publication figures

```powershell
python scripts/32_generate_architecture_ablation_figure.py
python scripts/33_generate_validation_only_sensitivity_figure.py
python scripts/34_generate_conflict_sensitivity_figure.py
python scripts/35_generate_controlled_cpu_efficiency_figure.py
python scripts/36_generate_multiclass_confusion_matrices.py
python scripts/37_generate_mi_stability_figure.py
```

The visual-style inventory and style lock are stored under `artifacts/manifests/visual_style/`.

## 21. Primary verification targets

| Verification item | Released target |
|---|---:|
| Dataset SHA-256 checks | 4/4 |
| Preprocessing registries | 60/60 passed |
| Final feature dimensions | 76 / 54 / 32 / 61 |
| Locked primary configurations | 56 |
| Primary held-out evaluations | 280 |
| Primary aggregate groups | 56 |
| Sensitivity evaluations | 140 |
| Sensitivity aggregate groups | 28 |
| Neural validation candidates | 400 |
| Statistical comparisons | 144 |
| Primary configuration lock | `bd7c9181e817f3f2e191145019b4e3c3079bea415d20cb6288c4dfcb772eaf30` |
| Sensitivity configuration lock | `3b005ee5b128f0ab8443edff36e84b1426aa7038cd91f7a6953b51e8fcecd286` |
| CPU benchmark ID | `ac3ee6eedf8f9a59` |
| GPU/memory benchmark ID | `157ef235b71e7d7f` |

## 22. Re-running versus auditing released evidence

The repository includes experimental outputs, audit records, manifests, configuration locks, and source hashes so the published evidence can be inspected without repeating every training run.

Fixed seeds substantially constrain stochastic variation, but small numerical differences can still occur across hardware, drivers, BLAS implementations, CUDA builds, or library versions. The principal reproduction targets are the same data-integrity policy, partitioning policy, train/validation/test separation, train-only fitted preprocessing, validation-only model selection, configuration locking before held-out testing, complete expected run counts, consistent aggregate conclusions, and numerically consistent metrics within normal floating-point tolerance.

## 23. Scope of the evidence

The study evaluates held-out performance independently within four IoT/IIoT intrusion-detection datasets. The released evidence does not establish cross-dataset transfer, temporal generalization, concept-drift robustness, open-set attack recognition, live online IDS operation, constrained-device deployment performance, end-to-end system latency, or end-to-end energy consumption.

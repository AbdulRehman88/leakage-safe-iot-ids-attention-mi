# Leakage-Safe Evaluation of Lightweight Attention and Mutual-Information Feature Selection for IoT and IIoT Intrusion Detection

This repository provides the complete research software, configuration, audit records, locked experimental evidence, diagnostics, and publication artifacts for the study:

**Leakage-Safe Evaluation of Lightweight Attention and Mutual-Information Feature Selection for IoT and IIoT Intrusion Detection**

## Canonical implementation

The executable study pipeline is located at:

`IDS_revision_phase1/IDS_revision_phase1/`

All reproducibility commands and scientific verification procedures are documented in **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)**.

## Study scope

The study independently evaluates four IoT/IIoT intrusion-detection datasets:

- CICIDS
- Edge-IIoTset
- MQTT-IoT-IDS2020
- X-IIoTID

Each dataset is evaluated for both binary and multiclass intrusion detection using five fixed seeds:

`42, 123, 2024, 3407, 7777`

Seven models are evaluated:

- MLP
- SHAT
- SHAT+MI
- SHAT+CA
- SHAT+CA+MI
- Random Forest
- XGBoost

## Leakage-safe evaluation design

The pipeline implements:

- exact full-row duplicate removal before partitioning;
- label-free effective-feature fingerprint grouping;
- group-contained 70/10/20 train/validation/test allocation;
- train-only feature-schema derivation;
- train-only imputation, categorical encoding, scaling, MI feature selection, and class weighting;
- validation-only model selection and early stopping;
- configuration locking before held-out test evaluation;
- one held-out test evaluation per locked run;
- five-seed aggregation;
- exact paired statistical comparisons;
- conflicting-group sensitivity analysis.

The preprocessing audit contains **60/60 validated dataset/task/seed/policy registries**.

## Reproducibility

The complete executable workflow, exact dataset SHA-256 hashes, tested software environment, configuration procedure, stage order, locked identifiers, expected run counts, and audit targets are provided in:

**[REPRODUCIBILITY.md](REPRODUCIBILITY.md)**

The exact tested Python dependencies are provided in:

`IDS_revision_phase1/IDS_revision_phase1/requirements-reproducibility.txt`

## Reproducibility boundary

The software pipeline begins from four prepared study-input CSV files:

- `CICIDS.csv`
- `Edge_Dataset.csv`
- `MQTT_IOT_IDS2020.csv`
- `X-IIOTID dataset.csv`

Their exact SHA-256 hashes are defined in `REPRODUCIBILITY.md` and enforced by the initialization workflow.

The repository does not include a separate procedure for reconstructing these four prepared CSV files from the complete upstream raw datasets. The hash-verified CSV files therefore define the reproducibility boundary of the software package. The datasets themselves are not redistributed here.

## Dataset-integrity interpretation

Exact duplicate removal changes empirical record frequencies when repeated observations are present, particularly for CICIDS and MQTT-IoT-IDS2020. Reported performance therefore characterizes the post-clean, group-contained benchmark artifacts rather than the occurrence frequencies or class prevalence of complete source-traffic populations.

Group-contained partitioning prevents identical effective-feature profiles from crossing train, validation, and test partitions. This strengthens leakage control while making the reported evaluation explicitly conditional on this partitioning policy.

## Core verification targets

| Verification item | Target |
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

## Locked experimental identifiers

Primary configuration lock:

`bd7c9181e817f3f2e191145019b4e3c3079bea415d20cb6288c4dfcb772eaf30`

Conflicting-group sensitivity lock:

`3b005ee5b128f0ab8443edff36e84b1426aa7038cd91f7a6953b51e8fcecd286`

Controlled CPU benchmark ID:

`ac3ee6eedf8f9a59`

Controlled GPU/memory benchmark ID:

`157ef235b71e7d7f`

## Statistical interpretation

The statistical analysis uses exact two-sided paired sign-flip tests over five paired seeds. With five pairs, the minimum attainable two-sided exact p-value is `0.0625`.

Across 144 prespecified comparisons, the released evidence contains no nominal p < 0.05 comparisons and no Holm-adjusted rejections. Model rankings are therefore interpreted descriptively rather than as evidence of statistically significant superiority.

## Efficiency interpretation

Reported latency and memory measurements are controlled model-level measurements. They do not represent complete end-to-end IDS deployment performance and exclude traffic capture, feature extraction, preprocessing, storage/network I/O, alerting, integration overhead, energy consumption, and constrained-device execution.

The term *lightweight* refers to relative model compactness and controlled model-level computational behavior within the evaluated setting.

## Scope of the evidence

The study evaluates held-out performance independently within each dataset. The released evidence does not establish:

- cross-dataset transfer;
- temporal generalization;
- concept-drift robustness;
- open-set attack recognition;
- live online IDS performance;
- constrained-device deployment performance;
- end-to-end system latency;
- end-to-end energy consumption.

## Provenance

Archived manifests may contain absolute Windows paths recorded during execution. These are provenance metadata only and are not required runtime paths. Executable configuration uses local paths supplied by the user.

## Releases and archival

Versioned software releases are published through GitHub Releases and archived through the repository Zenodo integration. For exact reproduction, use the software release corresponding to the cited research-software version together with the SHA-256-verified study inputs defined in `REPRODUCIBILITY.md`.

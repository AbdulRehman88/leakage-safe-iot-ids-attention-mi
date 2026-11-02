# IDS Evaluation Pipeline

This directory contains the canonical executable implementation of the study:

**Leakage-Safe Evaluation of Lightweight Attention and Mutual-Information Feature Selection for IoT and IIoT Intrusion Detection**

It contains the complete leakage-safe experimental workflow, including dataset-integrity auditing, group-contained partition generation, train-only preprocessing, validation-only model selection, locked held-out evaluation, sensitivity analysis, statistical testing, efficiency diagnostics, evidence locking, and publication-figure generation.

## Reproducibility

The complete reproducibility procedure is documented in the repository-root file:

`../../REPRODUCIBILITY.md`

That guide specifies:

- exact required study-input filenames and SHA-256 hashes;
- tested Python and package versions;
- environment setup;
- local configuration;
- complete execution order;
- expected run counts;
- configuration and evidence locks;
- audit targets;
- statistical interpretation;
- efficiency-measurement scope;
- study limitations.

## Local configuration

The canonical public configuration template is:

`configs/config.example.yaml`

For execution, create:

`configs/config.local.yaml`

from the public template and provide the local dataset paths as described in `../../REPRODUCIBILITY.md`.

## Core implementation

The Python package is located at:

`src/ids_revision/`

The staged executable workflow is located at:

`scripts/`

The scripts implement the complete study pipeline from input verification through publication-facing evidence generation.

## Experimental evidence

The repository contains the corresponding split registries, configuration locks, audit manifests, evaluation outputs, statistical results, diagnostic artifacts, and figure-generation records.

The principal released verification targets include:

- 4/4 dataset SHA-256 checks;
- 60/60 preprocessing registries passed;
- final feature dimensions of 76, 54, 32, and 61;
- 56 locked primary configurations;
- 280 primary held-out evaluations;
- 140 sensitivity evaluations;
- 400 neural validation candidates;
- 144 statistical comparisons.

## Provenance

Absolute filesystem paths appearing inside archived manifests are provenance metadata from the execution environment. They are not required runtime paths.

The executable workflow uses local paths supplied through the runtime configuration.

## Reproducibility boundary

The software pipeline begins from the four SHA-256-verified prepared study-input CSV files documented in `../../REPRODUCIBILITY.md`. The repository does not contain a separate raw-source-to-prepared-CSV reconstruction stage.

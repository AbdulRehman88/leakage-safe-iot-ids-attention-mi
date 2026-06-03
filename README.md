\# Leakage-Safe Evaluation of Lightweight Attention and Mutual-Information Feature Selection for IoT and IIoT Intrusion Detection



This repository contains the reproducible Python implementation for the paper:



\*\*Leakage-Safe Evaluation of Lightweight Attention and Mutual-Information Feature Selection for IoT and IIoT Intrusion Detection\*\*



\## Overview



The project implements a leakage-safe evaluation pipeline for lightweight neural intrusion detection models across four IoT/IIoT benchmark datasets:



\- CICIDS

\- Edge-IIoTset

\- MQTT-IoT-IDS2020

\- X-IIoTID



The pipeline evaluates binary and multiclass task settings using five random seeds and reports macro-F1, balanced accuracy, weighted-F1, ROC-AUC, confusion matrices, per-class reports, runtime, and trainable parameter counts.



\## Core Features



\- Leakage-safe train/validation/test splitting

\- Train-only imputation, categorical encoding, scaling, and MI feature selection

\- Validation-only early stopping

\- Held-out test-only final evaluation

\- Five-seed reporting

\- Architecture ablation:

&#x20; - MLP

&#x20; - SHAT

&#x20; - SHAT+MI

&#x20; - SHAT+CA

&#x20; - SHAT+CA+MI

\- MI top-k sensitivity: 10, 20, 30, 50, 100

\- Hidden-dimension sensitivity: 16, 32, 64, 128

\- Paper-ready tables and figures



\## Repository Structure



```text

configs/

&#x20; config.example.yaml



src/

&#x20; data/

&#x20; models/

&#x20; training/

&#x20; evaluation/

&#x20; utils/



scripts/

&#x20; generate\_paper\_tables\_figures\_publication.py



outputs/

&#x20; paper\_ready/

&#x20;   tables/

&#x20;   figures/


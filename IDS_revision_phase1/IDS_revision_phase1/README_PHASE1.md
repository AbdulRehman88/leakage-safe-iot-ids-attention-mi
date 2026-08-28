# IDS Revision Pipeline — Phase 1

This folder begins the reviewer-driven revision without modifying the submitted legacy pipeline.

## First audit

`01_audit_dataset_integrity.py` reproduces the original pre-split exact-row cleaning and stratified split logic, then audits:

- exact full-row duplicates;
- feature-identical duplicate groups after removing all known label columns;
- feature-identical groups carrying multiple labels;
- class counts before and after exact deduplication;
- exact feature-fingerprint overlap between train, validation, and test for every dataset, task, and submitted seed;
- candidate timestamp/session/device/host/IP/port columns for later group-aware or temporal sensitivity analysis;
- exact file hashes and shapes.

Run from the project root:

```powershell
python scripts/01_audit_dataset_integrity.py `
  --data-dir "..\..\data" `
  --output-dir "outputs\revision\integrity_audit"
```

Use the directory that actually contains these four files:

- `CICIDS.csv`
- `Edge_Dataset.csv`
- `MQTT_IOT_IDS2020.csv`
- `X-IIOTID dataset.csv`

This audit is read-only and does not overwrite legacy results.

## Provenance paths
Some archived result and audit CSV files retain absolute filesystem paths recorded during the original experimental runs. These fields are provenance metadata only and are not required for execution or reproduction. The executable scripts, source code, and public configuration use portable paths.

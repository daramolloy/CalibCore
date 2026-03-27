# Example run configurations

**Full documentation:** [`docs/configuration_layers.md`](../docs/configuration_layers.md) — YAML layout, quick start commands, validation, and how run config relates to `target_config` and library APIs.

**Commented reference (every key explained):** [`calibration_run_config_reference.yaml`](calibration_run_config_reference.yaml) — use alongside [`tests/test_images/run_*.yaml`](../tests/test_images/README.md#per-target-sample-run-configs-run_targetyaml) for target-specific examples.

**Whole-frame outlier rejection (drop bad views, then re-solve):** [`docs/frame_outlier_rejection.md`](../docs/frame_outlier_rejection.md) — behavior, tuning, and how it complements per-point outliers.

Place optional example `.yaml` / `.json` run files in this folder; paths in those files are usually relative to the repo root or your working directory.

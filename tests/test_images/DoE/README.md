# DoE sample images

**Real** calibration images for the `doe` target (bright spots on a dark field)—actual camera captures, not synthetic replacements. Keep files **flat** in this folder (no subfolders).

## Run

DoE uses a **single** image per invocation. Set `modules.target: doe` and `paths.image_input: file` (or omit `image_input` for auto). Pass that YAML with `--config` and the image with `--image`.

From the repository root (default camera model is `pinhole_radtan_dual`; RMS depends on exposure, grating match, and labeling quality on these **real** captures):

```bash
# Example: doe_sample.yaml contains modules, paths.target_config, pipeline.log_level, etc.
./build/default/CalibCore \
  --config doe_sample.yaml \
  --image ./tests/test_images/DoE/simulate_model1.png
```

### Where outputs go

Paths are relative to the **current working directory**; `outputs/` is created as needed (often gitignored).

| Artifact | Path | When |
|----------|------|------|
| JSON result | `outputs/calibration_result.json` | always |
| EEPROM | `outputs/calibration_eeprom.bin` | always |
| Summary (RMS / max reprojection) | `outputs/calibration_summary.md` | `--debug` |
| HTML summary | `outputs/calibration_summary.html` | `--debug` |
| Visualizations | `outputs/viz/` | `--debug` |
| Compare-all JSON | `outputs/calibration_model_comparison.json` | `compare-all` **and** `--debug` |
| Runtime profile | `outputs/runtime_profile.json` | `--debug` |

Pass **`--debug`** to enable the extras above (and debug logging).

### Reprojection error (example run)

RMS depends on how well **`doe_target.yaml`** matches the physical grating (λ, periods), lighting, and whether blob detection + lattice labeling find the correct diffraction orders. Use **`--debug`** for overlays and `outputs/viz/report.txt`. A **pinhole** model (`--camera-model pinhole`) is stricter than **`pinhole_radtan_dual`** (default): mild radial distortion can absorb small model mismatch on real spots, so pinhole RMS is often higher for the same image.

Tune `lambda_um` / `period_*_um` in `doe_target.yaml` for your grating. Blob count is **not** fixed; large images use stronger spatial NMS so the solver stays tractable.

The YAML must be OpenCV-readable (`%YAML:1.0` and `---` as in the bundled file).

## Windows / WSL

`*Zone.Identifier` sidecars can be ignored or gitignored (`*Zone.Identifier`).

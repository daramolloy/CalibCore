# Synthetic calibration datasets (hand-off)

Generated data normally lives under **`outputs/`** (gitignored). This page duplicates the
quick reference so it is available **on a fresh clone**.

## Radial polynomial camera (`radial_poly_cam`)

Generate a full multi-target pack (checkerboard, circular grid, ChArUco, DoE) with
known intrinsics, skew, and polynomial coefficients `a1`…`a5`:

```bash
# From repo root, with .venv and calib-render built
uv run python scripts/generate_radial_poly_synthetic_dataset.py \
    --output-dir outputs/synthetic_datasets/radial_poly_v1
```

| Flag | Purpose |
|------|---------|
| `--frames-per-target N` | Default 36 (enough for checkerboard/charuco quality gates). |
| `--no-realism` | Disable noise, vignetting, and colour cast (clean renders). |
| `--jpeg-quality 92` | Add JPEG compression artefacts after realism. |
| `--aggressive-poses` | Wider ±25° tilts (more variety; higher risk of bad checkerboard extrinsics). |
| `--targets checkerboard,circular` | Subset of targets. |

Each run writes `ground_truth.json`, `manifest.json`, per-target `README.md`, and
`<target>/images/frame_XXX.png` under the output directory.

Build **`calib_render.so`** first:

```bash
cmake --build build/default --target calib-render
```

**DoE subset:** grating periods default to **43.9 µm** (same as `CalibCore` / `DoETargetDetector`
defaults); pass the written `doe/target_config_snippet.yaml` with `--target-config` so rays match
the render. Ray-bundle tilt is **±0.5°** per axis. Planar targets use **±40°** board tilts by
default (unless `--aggressive-poses`).

See also `scripts/benchmark_synthetic.py` for automated model comparison on synthetic data.

## Committed CSV + per-camera image packs + sweep

For **100** `radial_poly_cam` profiles shipped as a CSV, optional large PNG packs, and a
`compare-all` sweep driver, see **`tests/test_images/synthetic/README.md`**.

# Synthetic test assets

## `radial_poly_gt_intrinsics_100.csv`

Ground-truth **intrinsic** parameter sets for the `radial_poly_cam` model (100 profiles, **`camera_index`** `0`…`99`).

### Column names (industry-style)

| Column | Meaning |
|--------|--------|
| `camera_index` | Zero-based profile id (0…99). |
| `image_width_pixels`, `image_height_pixels` | Reference image / active pixel array size used with the intrinsics. |
| `focal_length_x_pixels`, `focal_length_y_pixels` | Focal lengths in **pixels** (analogous to \(f_x, f_y\) in a pinhole camera matrix). |
| `principal_point_x_pixels`, `principal_point_y_pixels` | Principal point in **pixels** (often denoted \(c_x, c_y\) in OpenCV’s `K` matrix). |
| `skew_pixels` | Axis skew term in **pixels** (same role as the non-diagonal entry in a general `K` matrix). |
| `radial_poly_forward_a1` … `radial_poly_forward_a5` | Forward radial model coefficients for \(\rho(\theta)=\sum_{k=1}^{5} a_k\theta^k\) (see `RadialPolyCamModel` / `forwardCoefficientNames`). |
| `field_of_view_stratum_index` | Synthetic stratification: 0 = very narrow … 9 = very wide / fisheye (via focal length vs width). |
| `intrinsic_variation_profile_id` | Synthetic stratification for distortion / skew / anisotropy families (0…9). |
| `approx_horizontal_fov_deg_thin_lens` | \(2\arctan\bigl(\mathrm{width}/(2f_x)\bigr)\) in degrees — **thin-lens / pinhole** estimate only; ignores radial model. |
| `aspect_ratio_width_over_height` | `width / height`. |
| `focal_length_ratio_y_over_x` | \(f_y / f_x\) (sensor / focal “anisotropy”). |
| `profile_label` | Short text tag for browsing. |

Rows are chosen so \(\rho(\theta)\) is **strictly monotone** on a practical \(\theta\) range (stable unprojection). When `calib_render.so` is available at generation time, each row is also checked with a short **project → unproject** round-trip.

**OpenCV mapping:** intrinsics matrix `K` (with skew) is  
\(\begin{bmatrix} f_x & \gamma & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}\)  
with `focal_length_x_pixels` → \(f_x\), `focal_length_y_pixels` → \(f_y\), `skew_pixels` → \(\gamma\), principal point as above.

### Regenerate

From repo root (with `numpy`; optional `CALIB_RENDER_SO` for extra validation):

```bash
export CALIB_RENDER_SO="$PWD/build/default/calib_render.so"   # optional
uv sync   # once: installs numpy etc. from pyproject.toml
uv run python scripts/gen_radial_poly_gt_intrinsics_csv.py
```

Default `--seed` is **42** (reproducible).

---

## Calibration image packs (per camera × target)

Board distance is **scaled per camera** from focal length and resolution so long-focal (narrow FOV) profiles do not get postage-stamp targets; planar poses still vary in tilt and XY offset.

Generated **on demand** (not committed — see repo `.gitignore`) under:

`tests/test_images/synthetic/calibration_images/`

For each **camera index** from the CSV and each target (`checkerboard`, `circular`, `charuco`, `doe`), the script writes PNGs and a pack manifest.

**Frame counts:** planar targets default to **`--frames-per-target 30`** (pose variety). **DoE** defaults to **`--frames-per-doe 1`** per camera because the diffraction spot field is treated as **translation-invariant** for calibration here—extra DoE images would be redundant. Override either flag if you want more.

```bash
# Full pack (defaults): 100 cameras × (3 planar × 30 + DoE × 1) = 9100 images
export CALIB_RENDER_SO="$PWD/build/default/calib_render.so"
uv sync
uv run python scripts/generate_calibration_images_from_gt_csv.py

# Smoke test (camera 0 only; planar 2 frames, DoE still 1 unless you pass --frames-per-doe)
uv run python scripts/generate_calibration_images_from_gt_csv.py \
  --camera-indices 0 --frames-per-target 2
```

Progress: on a TTY, **nested** `tqdm` when installed — outer **Cameras×targets** counts **planar jobs** (one step per camera × checkerboard/circular/charuco) plus **one** step for the whole **DoE** pass (all cameras), e.g. **301** for 100 cameras with default targets. Inner bar counts PNGs for the current planar target or for all DoE images in that pass. Without `tqdm`, a single ASCII outer bar. Use `--no-progress` for plain lines only.

Layout:

- `calibration_images/camera_{idx:03d}/camera_gt.json` — intrinsics row for that profile  
- `calibration_images/camera_{idx:03d}/doe_target_config.yaml` — DoE grating YAML for `CalibCore`  
- `calibration_images/camera_{idx:03d}/{target}/images/frame_XXX.png`  
- `calibration_images/manifest.json` — index of all generated paths  

---

## Ground-truth recovery check (per model)

After the pack exists, compare **estimated** `CalibCore` intrinsics to each folder’s
`camera_gt.json` (linear \(f_x,f_y,c_x,c_y,\gamma\); plus radial-poly L2 when the model is
`radial_poly_cam`):

```bash
python3 scripts/synthetic_gt_recovery_eval.py \
  --calib-app ./build/default/CalibCore \
  --camera-indices 0
```

Use `--models pinhole,radial_poly_cam` to limit scope, or `--targets checkerboard` for one
target. CSV defaults to `outputs/synthetic_gt_recovery/gt_recovery_cameras_0.csv`.

Pytest (checkerboard + `radial_poly_cam` smoke only):  
`pytest tests/test_synthetic_gt_recovery.py -v`

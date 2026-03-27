#!/usr/bin/env python3
"""
Generate an all-inclusive synthetic intrinsic calibration dataset with ground truth
for the ``radial_poly_cam`` model.

Images are rendered through ``calib_render.so`` (same projection as the Ceres solver),
then post-processed for realism (sensor noise, vignetting, mild color cast, optional
JPEG).  Multiple target types are included so you can benchmark detection + solve
pipelines end-to-end.

Typical usage (from repo root, with .venv and calib-render built)::

    .venv/bin/python scripts/generate_radial_poly_synthetic_dataset.py \\
        --output-dir outputs/synthetic_datasets/radial_poly_v1

Then calibrate (example — checkerboard subset; use a run YAML from ``--dump-default-config``)::

    ./build/default/CalibCore \\
        --config checkerboard_run.yaml \\
        --image outputs/synthetic_datasets/radial_poly_v1/checkerboard/images

Set ``modules.target``, ``target_geometry``, ``paths.image_input: directory``, etc. in the YAML.

Writes ``outputs/calibration_result.json`` and ``outputs/calibration_eeprom.bin`` (and default viz under ``outputs/viz/``). Set ``pipeline.debug: 1`` for compare-all, profiling, and extra summaries.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except ModuleNotFoundError as exc:
    raise SystemExit(
        "OpenCV (cv2) required. Install e.g.:\n"
        "  uv pip install opencv-python-headless\n"
        "  sudo apt install python3-opencv"
    ) from exc

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_SCRIPT_DIR))

import benchmark_synthetic as _bs  # noqa: E402

_ORIGINAL_SAMPLE_POSE = _bs.sample_pose


def _pose_stable(rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
    """Board pose variety for intrinsic calibration (tilts + translation)."""
    rx = math.radians(rng.uniform(-40.0, 40.0))
    ry = math.radians(rng.uniform(-40.0, 40.0))
    rz = math.radians(rng.uniform(-40.0, 40.0))
    # Slightly wider translation so boards can stay in frame at large tilts.
    tz = rng.uniform(0.75, 1.65)
    tx = rng.uniform(-0.26, 0.26)
    ty = rng.uniform(-0.20, 0.20)
    return _bs.rvec_from_euler(rx, ry, rz), np.array(
        [[tx], [ty], [tz]], dtype=np.float64
    )


from benchmark_synthetic import (  # noqa: E402
    CalibCamera,
    TargetSpec,
    pts_to_camera_frame,
    render_checkerboard,
    render_dot_grid,
    render_doe_diffraction,
    points_visible,
)
from calib_render import available_models  # noqa: E402


# ---------------------------------------------------------------------------
# Default radial_poly_cam ground truth (polynomial rho(theta) = sum a_k theta^k)
# Coefficients chosen for mild wide-angle behaviour while keeping unproject stable.
# ---------------------------------------------------------------------------
DEFAULT_RADIAL_POLY_FWD = [1.0, 0.018, -0.012, 0.002, 0.0]  # a1..a5

# DoE: grating periods d_x, d_y (µm) and wavelength λ (µm). Defaults match CalibCore /
# DoETargetDetector (43.9 µm). Must match `doe/target_config_snippet.yaml` and
# `--target-config` when calibrating.
DOE_LAMBDA_UM = 0.6328
DOE_PERIOD_X_UM = 43.9
DOE_PERIOD_Y_UM = 43.9
# Sub-degree ray-bundle tilt only (DoE is effectively single-shot / vibration-limited).
DOE_EULER_MAX_DEG = (0.5, 0.5, 0.5)


def _default_intrinsics(
    width: int, height: int
) -> Tuple[float, float, float, float, float]:
    fx = width * 0.92
    fy = width * 0.905
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    skew = 0.35  # slight sensor misalignment (pixels)
    return fx, fy, cx, cy, skew


def make_gt_camera(
    width: int,
    height: int,
    fwd: Optional[List[float]] = None,
    skew: Optional[float] = None,
) -> CalibCamera:
    fx, fy, cx, cy, sk = _default_intrinsics(width, height)
    if skew is not None:
        sk = skew
    coeffs = list(fwd) if fwd is not None else list(DEFAULT_RADIAL_POLY_FWD)
    if "radial_poly_cam" not in available_models():
        raise RuntimeError(
            "radial_poly_cam not registered — rebuild calib-render / calib-models."
        )
    return CalibCamera(
        model_id="radial_poly_cam",
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        skew=sk,
        fwd_coeffs=coeffs,
    )


def apply_realism(
    bgr: np.ndarray,
    rng: random.Random,
    *,
    enable_effects: bool = True,
    noise_sigma: float = 2.8,
    vignetting: float = 0.32,
    color_jitter: float = 4.0,
    jpeg_quality: Optional[int] = None,
) -> np.ndarray:
    """Apply mild sensor/camera realism on top of synthetic render (optional)."""
    f = bgr.astype(np.float32)
    if enable_effects:
        h, w = f.shape[:2]
        cx, cy = w * 0.5, h * 0.5
        yy, xx = np.ogrid[:h, :w]
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(h, w) * 1.45
        vig = 1.0 - vignetting * (r**2)
        vig = np.clip(vig, 0.42, 1.0)[..., np.newaxis]
        f *= vig
        for c in range(3):
            f[..., c] += rng.uniform(-color_jitter, color_jitter)
        np_rng = np.random.default_rng(rng.randrange(2**31))
        f += np_rng.normal(0.0, noise_sigma, f.shape).astype(np.float32)
    f = np.clip(f, 0.0, 255.0).astype(np.uint8)

    if jpeg_quality is not None:
        ok, enc = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        if ok:
            f = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return f


def render_charuco(
    out_path: Path,
    width: int,
    height: int,
    rows: int,
    cols: int,
    square_m: float,
    marker_m: float,
    camera: CalibCamera,
    rng: random.Random,
    board_cell_px: int = 100,
) -> bool:
    """Warp a high-res ChArUco texture (DICT_4X4_50) through pinhole + radial_poly remap."""
    # Match C++ CharucoTargetDetector: CharucoBoard::create(cols+1, rows+1, ...)
    squares_x = cols + 1
    squares_y = rows + 1
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard(
        (squares_x, squares_y), square_m, marker_m, aruco_dict
    )

    board_w = squares_x * board_cell_px
    board_h = squares_y * board_cell_px
    tex = board.generateImage((board_w, board_h))
    if len(tex.shape) == 2:
        tex = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)
    else:
        tex = cv2.cvtColor(tex, cv2.COLOR_RGB2BGR) if tex.shape[2] == 3 else tex

    # Outer plane corners in target frame (z=0), metres — full board extent
    w_m = squares_x * square_m
    h_m = squares_y * square_m
    outer_world = np.array(
        [[0.0, 0.0, 0.0], [w_m, 0.0, 0.0], [w_m, h_m, 0.0], [0.0, h_m, 0.0]],
        dtype=np.float64,
    )
    pinhole = camera.as_pinhole()

    for _ in range(96):
        rvec, tvec = _bs.sample_pose(rng)
        outer_cam = pts_to_camera_frame(outer_world, rvec, tvec)
        outer_dist = camera.project(outer_cam)
        if np.any(np.isnan(outer_dist)):
            continue
        if not points_visible(outer_dist, width, height, margin=24.0):
            continue
        outer_pin = pinhole.project(outer_cam)
        src = np.array(
            [[0, 0], [board_w - 1, 0], [board_w - 1, board_h - 1], [0, board_h - 1]],
            dtype=np.float32,
        )
        hmat = cv2.getPerspectiveTransform(src, outer_pin.astype(np.float32))
        ideal = np.full((height, width, 3), 245, dtype=np.uint8)
        warped = cv2.warpPerspective(tex, hmat, (width, height))
        mask = cv2.warpPerspective(
            np.full((board_h, board_w), 255, dtype=np.uint8), hmat, (width, height)
        )
        ideal[mask > 0] = warped[mask > 0]
        map_x, map_y = camera.distortion_remap(width, height)
        frame = cv2.remap(
            ideal,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(245, 245, 245),
        )
        frame = cv2.GaussianBlur(frame, (3, 3), 0.0)
        cv2.imwrite(str(out_path), frame)
        return True
    return False


def generate_target_frames(
    out_subdir: Path,
    target_id: str,
    spec: TargetSpec,
    camera: CalibCamera,
    width: int,
    height: int,
    n_frames: int,
    rng: random.Random,
    realism: bool,
    jpeg_quality: Optional[int],
    charuco_marker_m: float,
    frame_progress: Optional[Any] = None,
) -> int:
    """If ``frame_progress`` is set (e.g. a ``tqdm`` bar), ``.update(1)`` is called per image written."""
    out_subdir.mkdir(parents=True, exist_ok=True)
    img_dir = out_subdir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    created = 0
    # Retry until we have n_frames successes so indices stay contiguous (frame_000…).
    max_attempts = max(512, n_frames * 128)
    attempts = 0
    while created < n_frames and attempts < max_attempts:
        attempts += 1
        path = img_dir / f"frame_{created:03d}.png"
        ok = False
        if target_id == "checkerboard":
            ok = render_checkerboard(path, width, height, spec, camera, rng)
        elif target_id == "circular":
            ok = render_dot_grid(
                path, width, height, spec, camera, rng, radius_px=11, invert=False
            )
        elif target_id == "doe":
            if (
                spec.lambda_um is None
                or spec.period_x_um is None
                or spec.period_y_um is None
            ):
                raise ValueError(
                    "DoE TargetSpec requires lambda_um, period_x_um, period_y_um"
                )
            ok = render_doe_diffraction(
                path,
                width,
                height,
                camera,
                rng,
                lambda_um=spec.lambda_um,
                period_x_um=spec.period_x_um,
                period_y_um=spec.period_y_um,
                euler_max_deg=DOE_EULER_MAX_DEG,
            )
        elif target_id == "charuco":
            if spec.rows is None or spec.cols is None or spec.pitch_m is None:
                raise ValueError("charuco TargetSpec requires rows, cols, pitch_m")
            ok = render_charuco(
                path,
                width,
                height,
                spec.rows,
                spec.cols,
                spec.pitch_m,
                charuco_marker_m,
                camera,
                rng,
            )
        else:
            raise ValueError(f"Unknown target {target_id}")

        if ok and path.exists():
            if realism or jpeg_quality is not None:
                img = cv2.imread(str(path))
                if img is not None:
                    img = apply_realism(
                        img,
                        rng,
                        enable_effects=realism,
                        jpeg_quality=jpeg_quality,
                    )
                    cv2.imwrite(str(path), img)
            created += 1
            if frame_progress is not None:
                upd = getattr(frame_progress, "update", None)
                if callable(upd):
                    upd(1)
        elif path.exists():
            path.unlink()
    return created


def write_readme(
    path: Path,
    out_dir: Path,
    width: int,
    height: int,
    targets_meta: List[Dict[str, Any]],
) -> None:
    lines = [
        "# Synthetic intrinsic dataset — `radial_poly_cam` ground truth",
        "",
        "Generated by `scripts/generate_radial_poly_synthetic_dataset.py`.",
        "Projection matches the C++ `RadialPolyCamModel` used in calibration.",
        "",
        "## Ground truth",
        "",
        "- See `ground_truth.json` for intrinsics, skew, and polynomial coefficients `a1`…`a5`.",
        f"- Image size: **{width}×{height}**",
        "",
        "## Included targets",
        "",
    ]
    for t in targets_meta:
        lines.append(
            f"- **{t['id']}** — {t['frames']} frames, `{t['subdir']}/images/frame_XXX.png`"
        )
        if t["id"] == "doe":
            lines.append(
                "  - Run: `--target doe` with `--target-config` "
                "(`lambda_um`, `period_x_um`, `period_y_um`); "
                "correspondences are integer diffraction orders (m,n), not a planar grid."
            )
        else:
            lines.append(
                f"  - Run: `--target {t['id']}` with rows/cols/square-size as in `manifest.json`."
            )
    lines.extend(
        [
            "",
            "## Requirements",
            "",
            "- **checkerboard** / **charuco**: quality gate needs ≥10 valid frames (default **36** per target).",
            "- Build **`calib_render.so`**: `cmake --build build/default --target calib-render`.",
            "",
            "## Example: checkerboard",
            "",
            "```bash",
            "# checkerboard.yaml: modules.target, target_geometry, paths.image_input: directory, …",
            f"./build/default/CalibCore --config checkerboard.yaml --image {out_dir}/checkerboard/images",
            "```",
            "",
            "## Example: ChArUco",
            "",
            "```bash",
            f"./build/default/CalibCore --config charuco.yaml --image {out_dir}/charuco/images",
            "```",
            "",
            "## Example: circular grid",
            "",
            "```bash",
            f"./build/default/CalibCore --config circular.yaml --image {out_dir}/circular/images",
            "```",
            "",
            "## Example: DoE",
            "",
            "Grating periods in the images match `doe/target_config_snippet.yaml` "
            "(default **43.9 µm**, aligned with `CalibCore` / `DoETargetDetector`). "
            "Set `paths.target_config` in the run YAML so 3D rays match the render.",
            "",
            "```bash",
            f"./build/default/CalibCore --config doe.yaml --image {out_dir}/doe/images",
            "```",
            "",
            "## Outputs & benchmarking",
            "",
            "Default run writes `outputs/calibration_result.json` and `outputs/calibration_eeprom.bin` "
            "(from repo root). Compare to `ground_truth.json` here. For multi-model sweeps, use "
            "`scripts/benchmark_synthetic.py`.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("Typical usage")[0].strip())
    p.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "outputs/synthetic_datasets/radial_poly_v1",
        help="Dataset root (created if missing).",
    )
    p.add_argument("--image-width", type=int, default=1920)
    p.add_argument("--image-height", type=int, default=1200)
    p.add_argument("--frames-per-target", type=int, default=36)
    p.add_argument("--seed", type=int, default=20260320)
    p.add_argument(
        "--no-realism", action="store_true", help="Skip noise/vignetting/color jitter."
    )
    p.add_argument(
        "--jpeg-quality",
        type=int,
        default=None,
        metavar="Q",
        help="If set, re-encode each frame as JPEG at quality Q (adds compression artefacts).",
    )
    p.add_argument(
        "--targets",
        type=str,
        default="checkerboard,circular,charuco,doe",
        help="Comma-separated subset of: checkerboard,circular,charuco,doe",
    )
    p.add_argument(
        "--charuco-marker-size",
        type=float,
        default=0.0175,
        help="ChArUco marker size (m), must match --marker-size when calibrating.",
    )
    p.add_argument(
        "--aggressive-poses",
        action="store_true",
        help="Use full ±25° benchmark tilts (more variety, higher risk of checkerboard flips).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    _bs.sample_pose = _ORIGINAL_SAMPLE_POSE if args.aggressive_poses else _pose_stable

    w, h = args.image_width, args.image_height
    rng = random.Random(args.seed)

    camera = make_gt_camera(w, h)
    fx, fy, cx, cy, sk = _default_intrinsics(w, h)

    target_specs: Dict[str, TargetSpec] = {
        "checkerboard": TargetSpec("checkerboard", pitch_m=0.025, rows=6, cols=9),
        "circular": TargetSpec("circular", pitch_m=0.02, rows=7, cols=7),
        "charuco": TargetSpec("charuco", pitch_m=0.025, rows=6, cols=9),
        "doe": TargetSpec(
            "doe",
            lambda_um=DOE_LAMBDA_UM,
            period_x_um=DOE_PERIOD_X_UM,
            period_y_um=DOE_PERIOD_Y_UM,
        ),
    }

    want = [t.strip() for t in args.targets.split(",") if t.strip()]
    for tid in want:
        if tid not in target_specs:
            raise SystemExit(
                f"Unknown target '{tid}'. Choose from {list(target_specs.keys())}"
            )

    schema_names = ["a1", "a2", "a3", "a4", "a5"]
    gt_payload: Dict[str, Any] = {
        "version": 1,
        "generator": "generate_radial_poly_synthetic_dataset.py",
        "camera_model": "radial_poly_cam",
        "image_width": w,
        "image_height": h,
        "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "skew": sk},
        "forward_coefficient_names": schema_names,
        "forward_distortion_coefficients": list(camera.fwd_coeffs),
        "notes": (
            "rho(theta) = sum_k a_k * theta^k for angle theta from optical axis; "
            "see RadialPolyCamModel in calib-models."
        ),
        "realism": {
            "enabled": not args.no_realism,
            "jpeg_quality": args.jpeg_quality,
        },
        "seed": args.seed,
    }

    manifest_targets: List[Dict[str, Any]] = []
    meta_for_readme: List[Dict[str, Any]] = []

    for tid in want:
        spec = target_specs[tid]
        sub = out_dir / tid
        n = generate_target_frames(
            sub,
            tid,
            spec,
            camera,
            w,
            h,
            args.frames_per_target,
            rng,
            realism=not args.no_realism,
            jpeg_quality=args.jpeg_quality,
            charuco_marker_m=args.charuco_marker_size,
        )
        entry: Dict[str, Any] = {
            "id": tid,
            "subdir": tid,
            "frames": n,
        }
        if tid != "doe":
            entry["rows"] = spec.rows
            entry["cols"] = spec.cols
            entry["pitch_m"] = spec.pitch_m
        if tid == "charuco":
            entry["marker_size_m"] = args.charuco_marker_size
        if tid == "doe":
            entry["lambda_um"] = DOE_LAMBDA_UM
            entry["period_x_um"] = DOE_PERIOD_X_UM
            entry["period_y_um"] = DOE_PERIOD_Y_UM
            entry["euler_max_deg"] = list(DOE_EULER_MAX_DEG)
            entry["target_config_file"] = "doe/target_config_snippet.yaml"
        manifest_targets.append(entry)
        meta_for_readme.append({"id": tid, "subdir": tid, "frames": n})

    gt_payload["targets"] = manifest_targets
    if "doe" in want:
        gt_payload["doe_synthetic_render"] = {
            "lambda_um": DOE_LAMBDA_UM,
            "period_x_um": DOE_PERIOD_X_UM,
            "period_y_um": DOE_PERIOD_Y_UM,
            "euler_max_deg_xyz": list(DOE_EULER_MAX_DEG),
            "doe_target_config": "doe/target_config_snippet.yaml",
        }
        doe_dir = out_dir / "doe"
        doe_dir.mkdir(parents=True, exist_ok=True)
        snippet = (
            "# CalibCore (from dataset root): add\n"
            "#   --target-config doe/target_config_snippet.yaml\n"
            "# DoE: wavelength + grating periods (µm); geometry is diffraction orders (m,n).\n"
            "doe:\n"
            f"  lambda_um: {DOE_LAMBDA_UM}\n"
            f"  period_x_um: {DOE_PERIOD_X_UM}\n"
            f"  period_y_um: {DOE_PERIOD_Y_UM}\n"
        )
        (doe_dir / "target_config_snippet.yaml").write_text(snippet, encoding="utf-8")

    (out_dir / "ground_truth.json").write_text(
        json.dumps(gt_payload, indent=2), encoding="utf-8"
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {"targets": manifest_targets, "ground_truth_file": "ground_truth.json"},
            indent=2,
        ),
        encoding="utf-8",
    )
    write_readme(out_dir / "README.md", out_dir, w, h, meta_for_readme)

    print(f"Wrote dataset under {out_dir}")
    print(
        f"  Targets: {', '.join(want)}  ({args.frames_per_target} frames each requested)"
    )
    print(f"  Ground truth: {out_dir / 'ground_truth.json'}")
    print(f"  Instructions:  {out_dir / 'README.md'}")


if __name__ == "__main__":
    main()

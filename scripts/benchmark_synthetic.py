#!/usr/bin/env python3
"""
Synthetic calibration benchmark suite.

Generates controlled synthetic datasets with known intrinsics *and distortion*,
runs CalibCore for multiple camera models and target types, and reports recovery
error + runtime.

Images are rendered through the same C++ camera model library used by the solver
(via calib_render.so / CalibCamera) so ground-truth projection is always consistent
with the calibration cost function.  Planar targets (checkerboard, circular grid)
receive correct lens distortion via a per-resolution backward-mapping remap;
DoE spots are projected as rays through the full camera model.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

try:
    import cv2
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing Python OpenCV bindings (cv2).\n"
        "Install with one of:\n"
        "  sudo apt install -y python3-opencv\n"
        "  python3 -m pip install opencv-python"
    ) from exc

# calib_render.py lives next to this script.
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from calib_render import CalibCamera
except Exception as _cr_err:
    raise SystemExit(
        f"Could not load calib_render: {_cr_err}\n"
        "Build it first with:\n"
        "  cmake --preset default && cmake --build --preset default --target calib-render"
    ) from _cr_err


CAMERA_MODELS: List[str] = [
    "pinhole",
    "brown_conrady",
    "brown_conrady_thin_prism",
    "pinhole_radtan_dual",
    "radial_poly_cam",
    "kannala_brandt_fisheye",
    "division_distortion",
    "pinhole_radial_symmetric",
    "omni",
    "double_sphere",
    "eucm",
    "scaramuzza_ocam",
    "rational_function",
    "generic_bspline",
]


@dataclass
class GroundTruthIntrinsics:
    """Kept for error-reporting against estimated intrinsics."""

    fx: float
    fy: float
    cx: float
    cy: float
    skew: float = 0.0
    fwd_coeffs: List[float] = field(default_factory=list)


@dataclass
class TargetSpec:
    """Planar targets: ``pitch_m``, ``rows``, ``cols``. DoE: ``lambda_um``, grating periods ``period_*_um``."""

    target_id: str
    pitch_m: Optional[float] = None
    rows: Optional[int] = None
    cols: Optional[int] = None
    lambda_um: Optional[float] = None
    period_x_um: Optional[float] = None
    period_y_um: Optional[float] = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run synthetic calibration benchmarks."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root containing build/default/CalibCore.",
    )
    parser.add_argument(
        "--calib-app",
        type=Path,
        default=None,
        help="Path to CalibCore binary (default: <repo-root>/build/default/CalibCore).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/benchmarks"),
        help="Directory where benchmark runs are written.",
    )
    parser.add_argument("--image-width", type=int, default=1920)
    parser.add_argument("--image-height", type=int, default=1200)
    parser.add_argument("--frames-per-target", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--targets",
        type=str,
        default="checkerboard,circular,doe",
        help="Comma-separated target IDs to benchmark.",
    )
    parser.add_argument(
        "--camera-models",
        type=str,
        default="all",
        help='Comma-separated camera model IDs or "all".',
    )
    parser.add_argument("--max-iterations", type=int, default=500)
    parser.add_argument(
        "--keep-images",
        action="store_true",
        help="Keep generated images (default keeps them anyway).",
    )
    return parser.parse_args()


def rvec_from_euler(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    rx_m = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz_m = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot = rz_m @ ry_m @ rx_m
    rvec, _ = cv2.Rodrigues(rot)
    return rvec


def pts_to_camera_frame(
    pts_world: np.ndarray, rvec: np.ndarray, tvec: np.ndarray
) -> np.ndarray:
    """Transform Nx3 world-frame points to camera frame using Rodrigues rvec + tvec."""
    R, _ = cv2.Rodrigues(rvec)
    return (R @ pts_world.T).T + tvec.flatten()


def sample_pose(rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
    rx = math.radians(rng.uniform(-25.0, 25.0))
    ry = math.radians(rng.uniform(-25.0, 25.0))
    rz = math.radians(rng.uniform(-25.0, 25.0))
    tz = rng.uniform(0.8, 1.8)
    tx = rng.uniform(-0.22, 0.22)
    ty = rng.uniform(-0.16, 0.16)
    return rvec_from_euler(rx, ry, rz), np.array([[tx], [ty], [tz]], dtype=np.float64)


def points_visible(
    points_2d: np.ndarray, width: int, height: int, margin: float = 8.0
) -> bool:
    xs = points_2d[:, 0]
    ys = points_2d[:, 1]
    return bool(
        np.all(xs >= margin)
        and np.all(xs < width - margin)
        and np.all(ys >= margin)
        and np.all(ys < height - margin)
    )


def metric_value(row: Dict[str, object], key: str) -> float:
    value = row.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    return float("nan")


def render_checkerboard(
    out_path: Path,
    width: int,
    height: int,
    spec: TargetSpec,
    camera: CalibCamera,
    rng: random.Random,
) -> bool:
    """Render a checkerboard through the full camera model (perspective + lens distortion).

    Pipeline:
    1. Project the 4 board corners with the *ideal pinhole* (no distortion) to get
       the warpPerspective destination — this gives the geometry-correct texture.
    2. Apply ``cv2.remap`` with ``camera.distortion_remap()`` to add the lens
       distortion on top, so that detected corners lie at the correct distorted
       pixel positions.
    """
    if spec.rows is None or spec.cols is None or spec.pitch_m is None:
        raise ValueError("checkerboard TargetSpec requires rows, cols, and pitch_m")
    squares_x = spec.cols + 1
    squares_y = spec.rows + 1
    board_cell_px = 120
    board_w = squares_x * board_cell_px
    board_h = squares_y * board_cell_px

    board = np.full((board_h, board_w, 3), 255, dtype=np.uint8)
    for y in range(squares_y):
        for x in range(squares_x):
            if (x + y) % 2 == 0:
                x0 = x * board_cell_px
                y0 = y * board_cell_px
                cv2.rectangle(
                    board,
                    (x0, y0),
                    (x0 + board_cell_px, y0 + board_cell_px),
                    color=(0, 0, 0),
                    thickness=-1,
                )

    board_w_m = squares_x * spec.pitch_m
    board_h_m = squares_y * spec.pitch_m
    outer_world = np.array(
        [
            [0.0, 0.0, 0.0],
            [board_w_m, 0.0, 0.0],
            [board_w_m, board_h_m, 0.0],
            [0.0, board_h_m, 0.0],
        ],
        dtype=np.float64,
    )
    pinhole = camera.as_pinhole()

    for _ in range(64):
        rvec, tvec = sample_pose(rng)
        outer_cam = pts_to_camera_frame(outer_world, rvec, tvec)

        # Visibility check uses distorted projection (what the detector sees).
        outer_dist = camera.project(outer_cam)
        if np.any(np.isnan(outer_dist)):
            continue
        if not points_visible(outer_dist, width, height, margin=20.0):
            continue

        # Homography from the ideal pinhole so the board texture isn't pre-distorted.
        outer_pin = pinhole.project(outer_cam)
        src = np.array(
            [[0, 0], [board_w - 1, 0], [board_w - 1, board_h - 1], [0, board_h - 1]],
            dtype=np.float32,
        )
        hmat = cv2.getPerspectiveTransform(src, outer_pin.astype(np.float32))
        ideal = np.full((height, width, 3), 245, dtype=np.uint8)
        warped = cv2.warpPerspective(board, hmat, (width, height))
        mask = cv2.warpPerspective(
            np.full((board_h, board_w), 255, dtype=np.uint8), hmat, (width, height)
        )
        ideal[mask > 0] = warped[mask > 0]

        # Apply lens distortion via backward remap (cached per resolution).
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


def render_dot_grid(
    out_path: Path,
    width: int,
    height: int,
    spec: TargetSpec,
    camera: CalibCamera,
    rng: random.Random,
    radius_px: int,
    invert: bool = False,
) -> bool:
    """Render a circular dot grid projected through the full camera model."""
    if spec.rows is None or spec.cols is None or spec.pitch_m is None:
        raise ValueError(
            "circular dot grid TargetSpec requires rows, cols, and pitch_m"
        )
    pts_world = np.array(
        [
            [c * spec.pitch_m, r * spec.pitch_m, 0.0]
            for r in range(spec.rows)
            for c in range(spec.cols)
        ],
        dtype=np.float64,
    )

    for _ in range(64):
        rvec, tvec = sample_pose(rng)
        pts_cam = pts_to_camera_frame(pts_world, rvec, tvec)
        pts_2d = camera.project(pts_cam)
        if np.any(np.isnan(pts_2d)):
            continue
        if not points_visible(pts_2d, width, height, margin=16.0):
            continue
        bg = 32 if invert else 245
        fg = 245 if invert else 20
        frame = np.full((height, width, 3), bg, dtype=np.uint8)
        for p in pts_2d:
            cv2.circle(
                frame,
                (int(round(p[0])), int(round(p[1]))),
                radius_px,
                (fg, fg, fg),
                -1,
                cv2.LINE_AA,
            )
        frame = cv2.GaussianBlur(frame, (3, 3), 0.0)
        cv2.imwrite(str(out_path), frame)
        return True
    return False


def _enumerate_doe_orders_all_physical(
    lambda_um: float,
    period_x_um: float,
    period_y_um: float,
    max_polar_angle_deg: float,
    max_abs_order: Optional[int],
) -> List[Tuple[int, int, float, float, float]]:
    """All integer orders (m,n) allowed by the **2D grating equation** (propagating beam).

    Normal incidence on a rectangular grating: u_x = mλ/d_x, u_y = nλ/d_y (direction sines in
    the DoE frame). Real orders require u_x² + u_y² < 1; then u_z = √(1 − u_x² − u_y²) and
    tangents tan_x = u_x/u_z, tan_y = u_y/u_z for projection (same convention as DoETargetDetector).

    This is **not** independent 1D laws per axis (which would wrongly treat (m,n) corners).
    Angular step |θ(m+1)−θ(m)| grows with |m| — not a constant pitch between orders.

    Returns list of (m, n, tan_x, tan_y, intensity_gaussian).
    """
    lam = max(lambda_um, 1e-12)
    m_max = int(math.floor((1.0 - 1e-9) * period_x_um / lam))
    sigma = max(m_max, 1) / 2.45
    orders: List[Tuple[int, int, float, float, float]] = []
    for m in range(-m_max, m_max + 1):
        if max_abs_order is not None and abs(m) > max_abs_order:
            continue
        ux = m * lam / period_x_um
        ux2 = ux * ux
        if ux2 >= 1.0 - 1e-14:
            continue
        max_n_float = math.sqrt(max(0.0, 1.0 - ux2)) * period_y_um / lam - 1e-9
        n_bound = int(math.floor(max_n_float))
        if max_abs_order is not None:
            n_bound = min(n_bound, max_abs_order)
        for n in range(-n_bound, n_bound + 1):
            uy = n * lam / period_y_um
            s2 = ux2 + uy * uy
            if s2 >= 1.0 - 1e-12:
                continue
            uz = math.sqrt(1.0 - s2)
            tan_x = ux / uz
            tan_y = uy / uz
            alpha_deg = math.degrees(math.acos(max(-1.0, min(1.0, uz))))
            if alpha_deg > max_polar_angle_deg + 1e-6:
                continue
            intensity = math.exp(-0.5 * ((m / sigma) ** 2 + (n / sigma) ** 2))
            orders.append((m, n, tan_x, tan_y, intensity))
    return orders


def render_doe_diffraction(
    out_path: Path,
    width: int,
    height: int,
    camera: CalibCamera,
    rng: random.Random,
    lambda_um: float = 0.6328,
    period_x_um: float = 43.9,
    period_y_um: float = 43.9,
    euler_max_deg: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    image_margin_px: float = 6.0,
    max_polar_angle_deg: float = 90.0,
    max_abs_order: Optional[int] = None,
    min_spots_drawn: int = 4,
) -> bool:
    """Render a DoE diffraction pattern projected through the full camera model.

    Enumerates **all** integer orders (m, n) inside the propagating region u_x²+u_y²<1
    with u_x=mλ/d_x, u_y=nλ/d_y, and keeps rays whose
    polar angle from +Z in the DoE frame is at most ``max_polar_angle_deg``
    (default 90°).  After a small camera-frame rotation, each ray is projected;
    **only spots whose pixels fall inside the image** (within ``image_margin_px``)
    are drawn — peripheral / out-of-FOV orders are skipped per-ray.

    Tighter ``period_*_um`` increases angular spread; keep in sync with
    ``DoETargetDetector`` / ``--target-config``.
    """
    orders = _enumerate_doe_orders_all_physical(
        lambda_um, period_x_um, period_y_um, max_polar_angle_deg, max_abs_order
    )
    if len(orders) < 1:
        return False

    rays_doe = np.array(
        [[tx, ty, 1.0] for (_, _, tx, ty, _) in orders], dtype=np.float64
    )
    intensities = np.array([iv for (_, _, _, _, iv) in orders])

    emx, emy, emz = euler_max_deg
    margin = float(image_margin_px)
    cos_limit = math.cos(math.radians(min(max_polar_angle_deg, 89.999)))

    for _ in range(200):
        rx = math.radians(rng.uniform(-emx, emx))
        ry = math.radians(rng.uniform(-emy, emy))
        rz = math.radians(rng.uniform(-emz, emz))
        R, _ = cv2.Rodrigues(rvec_from_euler(rx, ry, rz))

        rays_cam = (R @ rays_doe.T).T
        frame = np.full((height, width), 30, dtype=np.uint8)
        drawn = 0

        for i in range(rays_cam.shape[0]):
            ray = rays_cam[i]
            nrm = float(np.linalg.norm(ray))
            if nrm < 1e-15:
                continue
            # Polar angle from +Z in camera frame (0° = boresight, 90° = perpendicular).
            cos_a = float(ray[2]) / nrm
            if cos_a < cos_limit - 1e-9:
                continue
            if ray[2] < 1e-9:
                continue

            pt = camera.project(ray.reshape(1, 3))
            if np.any(np.isnan(pt)):
                continue
            u, v = float(pt[0, 0]), float(pt[0, 1])
            if u < margin or v < margin or u >= width - margin or v >= height - margin:
                continue

            intensity = float(intensities[i])
            radius_px = max(2, min(6, int(round(1.25 + 2.75 * intensity))))
            brightness = max(95, min(255, int(round(55 + 185 * intensity))))
            cv2.circle(
                frame,
                (int(round(u)), int(round(v))),
                radius_px,
                int(brightness),
                -1,
                cv2.LINE_AA,
            )
            drawn += 1

        if drawn < min_spots_drawn:
            continue

        frame = cv2.GaussianBlur(frame, (3, 3), 0.0)
        cv2.imwrite(str(out_path), cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
        return True

    return False


def generate_dataset(
    target_dir: Path,
    spec: TargetSpec,
    camera: CalibCamera,
    width: int,
    height: int,
    frame_count: int,
    rng: random.Random,
) -> int:
    images_dir = target_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    created = 0
    for i in range(frame_count):
        out_path = images_dir / f"frame_{i:03d}.png"
        ok = False
        if spec.target_id == "checkerboard":
            ok = render_checkerboard(out_path, width, height, spec, camera, rng)
        elif spec.target_id == "circular":
            ok = render_dot_grid(
                out_path, width, height, spec, camera, rng, radius_px=11, invert=False
            )
        elif spec.target_id == "doe":
            if (
                spec.lambda_um is None
                or spec.period_x_um is None
                or spec.period_y_um is None
            ):
                raise ValueError(
                    "DoE TargetSpec requires lambda_um, period_x_um, period_y_um"
                )
            # Wider tilts for multi-model benchmark variety (not single-shot DoE realism).
            ok = render_doe_diffraction(
                out_path,
                width,
                height,
                camera,
                rng,
                lambda_um=spec.lambda_um,
                period_x_um=spec.period_x_um,
                period_y_um=spec.period_y_um,
                euler_max_deg=(12.0, 12.0, 8.0),
                image_margin_px=20.0,
            )
        if ok:
            created += 1
    return created


def run_calibration_app(
    calib_app: Path,
    work_dir: Path,
    images_dir: Path,
    out_json: Path,
    out_eeprom: Path,
    target: TargetSpec,
    camera_model: str,
    max_iterations: int,
) -> Tuple[int, float, str, str]:
    """Run CalibCore with cwd=work_dir so fixed outputs/ paths stay isolated; copy JSON/EEPROM to out_*."""
    work_dir.mkdir(parents=True, exist_ok=True)
    run_yaml = work_dir / "_benchmark_run.yaml"
    if target.target_id != "doe":
        if target.rows is None or target.cols is None or target.pitch_m is None:
            raise ValueError(
                f"{target.target_id} calibration requires rows, cols, and pitch_m on TargetSpec"
            )
        body = (
            f"%YAML:1.0\n---\n"
            f"mode: single\n"
            f"paths:\n"
            f"  image_input: directory\n"
            f'  target_config: ""\n'
            f"modules:\n"
            f"  target: {target.target_id}\n"
            f"  camera_model: {camera_model}\n"
            f"  solver: ceres\n"
            f"  eeprom_layout: basic_v1\n"
            f"target_geometry:\n"
            f"  rows: {target.rows}\n"
            f"  cols: {target.cols}\n"
            f"  square_size: {target.pitch_m}\n"
            f"solver:\n"
            f"  max_iterations: {max_iterations}\n"
        )
    else:
        if (
            target.lambda_um is None
            or target.period_x_um is None
            or target.period_y_um is None
        ):
            raise ValueError(
                "DoE calibration requires lambda_um, period_x_um, period_y_um on TargetSpec"
            )
        doe_cfg = work_dir / "_benchmark_doe_target.yaml"
        doe_cfg.write_text(
            "%YAML:1.0\n---\ndoe:\n"
            f"  lambda_um: {target.lambda_um}\n"
            f"  period_x_um: {target.period_x_um}\n"
            f"  period_y_um: {target.period_y_um}\n",
            encoding="utf-8",
        )
        body = (
            f"%YAML:1.0\n---\n"
            f"mode: single\n"
            f"paths:\n"
            f"  image_input: directory\n"
            f'  target_config: "_benchmark_doe_target.yaml"\n'
            f"modules:\n"
            f"  target: doe\n"
            f"  camera_model: {camera_model}\n"
            f"  solver: ceres\n"
            f"  eeprom_layout: basic_v1\n"
            f"solver:\n"
            f"  max_iterations: {max_iterations}\n"
        )
    run_yaml.write_text(body, encoding="utf-8")
    cmd = [
        str(calib_app),
        "--config",
        str(run_yaml.resolve()),
        "--image",
        str(images_dir.resolve()),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(work_dir), capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    src_json = work_dir / "outputs" / "calibration_result.json"
    src_eeprom = work_dir / "outputs" / "calibration_eeprom.bin"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if src_json.exists():
        shutil.copy2(src_json, out_json)
    if src_eeprom.exists():
        shutil.copy2(src_eeprom, out_eeprom)
    return proc.returncode, elapsed, proc.stdout, proc.stderr


def intrinsics_errors(
    estimated: Dict[str, float], gt: GroundTruthIntrinsics
) -> Dict[str, float]:
    fx_e = float(estimated.get("fx", 0.0))
    fy_e = float(estimated.get("fy", 0.0))
    cx_e = float(estimated.get("cx", 0.0))
    cy_e = float(estimated.get("cy", 0.0))
    skew_e = float(estimated.get("skew", 0.0))
    errors: Dict[str, float] = {
        "fx_abs_err": abs(fx_e - gt.fx),
        "fy_abs_err": abs(fy_e - gt.fy),
        "cx_abs_err": abs(cx_e - gt.cx),
        "cy_abs_err": abs(cy_e - gt.cy),
        "skew_abs_err": abs(skew_e - gt.skew),
        "fx_rel_err_pct": abs(fx_e - gt.fx) / max(abs(gt.fx), 1e-9) * 100.0,
        "fy_rel_err_pct": abs(fy_e - gt.fy) / max(abs(gt.fy), 1e-9) * 100.0,
    }
    # Distortion recovery error vs ground truth (L2 over forward coefficients).
    gt_fwd = np.array(gt.fwd_coeffs, dtype=np.float64) if gt.fwd_coeffs else np.zeros(0)
    est_fwd_raw = estimated.get("forward_distortion_coefficients")
    if isinstance(est_fwd_raw, list):
        est_fwd = np.array(est_fwd_raw, dtype=np.float64)
        n = max(len(gt_fwd), len(est_fwd))
        gt_pad = np.pad(gt_fwd, (0, max(0, n - len(gt_fwd))))
        est_pad = np.pad(est_fwd, (0, max(0, n - len(est_fwd))))
        errors["fwd_dist_gt_l2"] = float(np.linalg.norm(gt_pad - est_pad))
    else:
        errors["fwd_dist_gt_l2"] = float("nan")
    return errors


def ensure_calib_app(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"CalibCore not found at '{path}'. Build first with:\n"
            "  cmake --preset default && cmake --build --preset default"
        )


def default_target_specs(target_ids: Iterable[str]) -> List[TargetSpec]:
    spec_map: Dict[str, TargetSpec] = {
        "checkerboard": TargetSpec("checkerboard", pitch_m=0.025, rows=6, cols=9),
        "circular": TargetSpec("circular", pitch_m=0.02, rows=7, cols=7),
        "doe": TargetSpec("doe", lambda_um=0.6328, period_x_um=43.9, period_y_um=43.9),
    }
    specs = []
    for tid in target_ids:
        if tid not in spec_map:
            raise ValueError(
                f"Unsupported synthetic target '{tid}'. Supported: {', '.join(spec_map.keys())}"
            )
        specs.append(spec_map[tid])
    return specs


def write_markdown_report(
    report_path: Path,
    run_name: str,
    gt: GroundTruthIntrinsics,
    width: int,
    height: int,
    frames: int,
    rows: List[Dict[str, object]],
) -> None:
    by_target: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        by_target.setdefault(str(row["target"]), []).append(row)

    lines = []
    lines.append(f"# Synthetic Calibration Benchmark Report: {run_name}")
    lines.append("")
    lines.append("## Ground Truth")
    lines.append("")
    lines.append(f"- Image size: `{width}x{height}`")
    lines.append(f"- Frames per target: `{frames}`")
    lines.append(
        f"- Intrinsics: `fx={gt.fx:.3f}, fy={gt.fy:.3f}, cx={gt.cx:.3f}, cy={gt.cy:.3f}, skew={gt.skew:.3f}`"
    )
    dist_str = (
        ", ".join(f"{v:.4f}" for v in gt.fwd_coeffs) if gt.fwd_coeffs else "all-zero"
    )
    lines.append(f"- Ground-truth forward distortion (brown\\_conrady): `[{dist_str}]`")
    lines.append("")

    for target, trows in by_target.items():
        ok_rows = [r for r in trows if bool(r["json_loaded"])]
        ok_rows.sort(
            key=lambda r: (
                metric_value(r, "fx_rel_err_pct") + metric_value(r, "fy_rel_err_pct"),
                metric_value(r, "runtime_sec"),
            )
        )
        lines.append(f"## Target: `{target}`")
        lines.append("")
        if not ok_rows:
            lines.append("No successful runs produced parseable JSON.")
            lines.append("")
            continue
        lines.append(
            "| rank | model | converged | fx err % | fy err % | cx err px | cy err px | distortion l2 | rms px | runtime s |"
        )
        lines.append("|---:|---|:---:|---:|---:|---:|---:|---:|---:|---:|")
        for i, r in enumerate(ok_rows[:10], start=1):
            lines.append(
                f"| {i} | `{r['camera_model']}` | `{r['converged']}` | {metric_value(r, 'fx_rel_err_pct'):.4f} | "
                f"{metric_value(r, 'fy_rel_err_pct'):.4f} | {metric_value(r, 'cx_abs_err'):.3f} | "
                f"{metric_value(r, 'cy_abs_err'):.3f} | {metric_value(r, 'forward_dist_l2'):.6f} | "
                f"{metric_value(r, 'rms_reprojection_px'):.6f} | {metric_value(r, 'runtime_sec'):.3f} |"
            )
        lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append("- Ranking uses intrinsics recovery error first, then runtime.")
    lines.append("- Compare targets and models using `results.csv` for full data.")
    lines.append("- Failed runs retain `stderr_tail` in CSV for debugging.")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    repo_root = args.repo_root.resolve()
    calib_app = (
        args.calib_app.resolve()
        if args.calib_app
        else (repo_root / "build/default/CalibCore")
    )
    ensure_calib_app(calib_app)

    target_ids = [t.strip() for t in args.targets.split(",") if t.strip()]
    target_specs = default_target_specs(target_ids)
    if args.camera_models.strip().lower() == "all":
        camera_models = CAMERA_MODELS
    else:
        camera_models = [m.strip() for m in args.camera_models.split(",") if m.strip()]

    run_name = dt.datetime.now().strftime("synthetic_%Y%m%d_%H%M%S")
    run_root = (repo_root / args.output_root / run_name).resolve()
    datasets_root = run_root / "datasets"
    results_root = run_root / "results"
    datasets_root.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)

    # Ground-truth camera: mild Brown-Conrady barrel distortion so the benchmark
    # actually tests distortion recovery (not just focal length recovery).
    _fx = args.image_width * 0.92
    _fy = args.image_width * 0.91
    _cx = (args.image_width - 1) * 0.5
    _cy = (args.image_height - 1) * 0.5
    _fwd = [-0.15, 0.05, 0.001, 0.001, 0.0]  # k1 k2 p1 p2 k3

    gt_camera = CalibCamera(
        model_id="brown_conrady",
        fx=_fx,
        fy=_fy,
        cx=_cx,
        cy=_cy,
        fwd_coeffs=_fwd,
    )
    gt = GroundTruthIntrinsics(fx=_fx, fy=_fy, cx=_cx, cy=_cy, fwd_coeffs=_fwd)

    (run_root / "ground_truth.json").write_text(
        json.dumps(
            {
                "image_width": args.image_width,
                "image_height": args.image_height,
                "intrinsics": {"fx": _fx, "fy": _fy, "cx": _cx, "cy": _cy, "skew": 0.0},
                "distortion_model": "brown_conrady",
                "forward_distortion_coefficients": _fwd,
                "seed": args.seed,
                "frames_per_target": args.frames_per_target,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 1) Generate synthetic image datasets per target.
    generated_counts: Dict[str, int] = {}
    for spec in target_specs:
        tdir = datasets_root / spec.target_id
        n = generate_dataset(
            target_dir=tdir,
            spec=spec,
            camera=gt_camera,
            width=args.image_width,
            height=args.image_height,
            frame_count=args.frames_per_target,
            rng=rng,
        )
        generated_counts[spec.target_id] = n

    rows: List[Dict[str, object]] = []
    app_work = results_root / "_app_work"
    # 2) Run CalibCore for each target x camera_model.
    for spec in target_specs:
        images_dir = datasets_root / spec.target_id / "images"
        for model_id in camera_models:
            out_json = results_root / f"{spec.target_id}__{model_id}.json"
            out_eeprom = results_root / f"{spec.target_id}__{model_id}.bin"
            rc, elapsed, stdout, stderr = run_calibration_app(
                calib_app=calib_app,
                work_dir=app_work,
                images_dir=images_dir,
                out_json=out_json,
                out_eeprom=out_eeprom,
                target=spec,
                camera_model=model_id,
                max_iterations=args.max_iterations,
            )

            record: Dict[str, object] = {
                "target": spec.target_id,
                "camera_model": model_id,
                "return_code": rc,
                "runtime_sec": elapsed,
                "frames_requested": args.frames_per_target,
                "frames_generated": generated_counts.get(spec.target_id, 0),
                "json_loaded": False,
                "converged": False,
                "rms_reprojection_px": float("nan"),
                "max_reprojection_px": float("nan"),
                "fx_abs_err": float("nan"),
                "fy_abs_err": float("nan"),
                "cx_abs_err": float("nan"),
                "cy_abs_err": float("nan"),
                "skew_abs_err": float("nan"),
                "fx_rel_err_pct": float("nan"),
                "fy_rel_err_pct": float("nan"),
                "forward_dist_l2": float("nan"),
                "stderr_tail": stderr[-800:].replace("\n", " ").strip(),
                "stdout_tail": stdout[-800:].replace("\n", " ").strip(),
            }

            if out_json.exists():
                try:
                    payload = json.loads(out_json.read_text(encoding="utf-8"))
                    intr_est = payload.get("intrinsics", {})
                    errs = intrinsics_errors(intr_est, gt)
                    fwd = payload.get("forwardDistortion", [])
                    dist_l2 = (
                        float(np.linalg.norm(np.array(fwd, dtype=np.float64)))
                        if isinstance(fwd, list)
                        else float("nan")
                    )
                    record.update(
                        {
                            "json_loaded": True,
                            "converged": bool(payload.get("converged", False)),
                            "rms_reprojection_px": float(
                                payload.get("quality", {}).get(
                                    "rmsReprojectionError", float("nan")
                                )
                            ),
                            "max_reprojection_px": float(
                                payload.get("quality", {}).get(
                                    "maxReprojectionError", float("nan")
                                )
                            ),
                            "forward_dist_l2": dist_l2,
                        }
                    )
                    record.update(errs)
                except Exception as exc:  # pylint: disable=broad-except
                    record["stderr_tail"] = (
                        f"{record['stderr_tail']} JSON_PARSE_ERROR: {exc}"
                    )
            rows.append(record)

    # 3) Persist machine-readable benchmark outputs.
    results_csv = run_root / "results.csv"
    fieldnames = [
        "target",
        "camera_model",
        "return_code",
        "runtime_sec",
        "frames_requested",
        "frames_generated",
        "json_loaded",
        "converged",
        "rms_reprojection_px",
        "max_reprojection_px",
        "fx_abs_err",
        "fy_abs_err",
        "cx_abs_err",
        "cy_abs_err",
        "skew_abs_err",
        "fx_rel_err_pct",
        "fy_rel_err_pct",
        "forward_dist_l2",
        "stderr_tail",
        "stdout_tail",
    ]
    with results_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    by_target: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        by_target.setdefault(str(row["target"]), []).append(row)
    summary_csv = run_root / "summary_best_by_target.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "target",
                "best_model",
                "converged",
                "fx_rel_err_pct",
                "fy_rel_err_pct",
                "rms_reprojection_px",
                "runtime_sec",
            ]
        )
        for target, trows in by_target.items():
            valid = [r for r in trows if bool(r["json_loaded"])]
            if not valid:
                writer.writerow([target, "", "", "", "", "", ""])
                continue
            valid.sort(
                key=lambda r: (
                    metric_value(r, "fx_rel_err_pct")
                    + metric_value(r, "fy_rel_err_pct"),
                    metric_value(r, "runtime_sec"),
                )
            )
            best = valid[0]
            writer.writerow(
                [
                    target,
                    best["camera_model"],
                    best["converged"],
                    best["fx_rel_err_pct"],
                    best["fy_rel_err_pct"],
                    best["rms_reprojection_px"],
                    best["runtime_sec"],
                ]
            )

    report_md = run_root / "report.md"
    write_markdown_report(
        report_path=report_md,
        run_name=run_name,
        gt=gt,
        width=args.image_width,
        height=args.image_height,
        frames=args.frames_per_target,
        rows=rows,
    )

    if not args.keep_images:
        # Keep by default for inspectability; opt-out behavior can be enabled later.
        pass

    print(f"Synthetic benchmark finished: {run_root}")
    print(f"- results: {results_csv}")
    print(f"- summary: {summary_csv}")
    print(f"- report:  {report_md}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Generate a reproducible CSV of 100 diverse ``radial_poly_cam`` intrinsic ground-truth rows.

Coverage goals:
  * FOV: very narrow (tele) → super fisheye via fx/fy scale vs image size
  * Aspect ratios: multiple (W,H) presets
  * fy/fx ratio, skew, principal-point offset
  * Forward polynomial rho(theta) = sum_k a_k theta^k with varied realistic distortion

Output (default): ``tests/test_images/synthetic/radial_poly_gt_intrinsics_100.csv``
Column names follow common photogrammetry / calibration-report wording (focal lengths and
principal point in **pixels**, explicit ``*_pixels`` suffixes, skew in pixels).

Optional: set ``CALIB_RENDER_SO`` and build ``calib-render`` to run project/unproject round-trip checks.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))


def rho_theta(theta: float, a: Sequence[float]) -> float:
    """Match C++ RadialPolyCamModel::thetaToRho: rho = sum_k a_k * theta^(k+1)."""
    t = theta
    s = 0.0
    for c in a:
        s += c * t
        t *= theta
    return s


def drho_dtheta(theta: float, a: Sequence[float]) -> float:
    """Derivative of rho w.r.t. theta for positive monotonicity checks."""
    # rho = a0*th + a1*th^2 + a2*th^3 + ...
    # drho/dth = a0 + 2*a1*th + 3*a2*th^2 + ...
    d = 0.0
    th_pow = 1.0
    for k, c in enumerate(a):
        d += float(k + 1) * c * th_pow
        th_pow *= theta
    return d


def coeffs_valid_monotone(
    a: Sequence[float],
    theta_max: float = 1.45,
    n_samples: int = 90,
) -> bool:
    """Require strictly increasing rho(theta) and drho/dtheta > 0 on (0, theta_max]."""
    if len(a) < 1 or a[0] <= 0.05:
        return False
    prev = -1.0
    for i in range(1, n_samples + 1):
        th = theta_max * i / n_samples
        r = rho_theta(th, a)
        if r <= prev + 1e-10:
            return False
        prev = r
        if drho_dtheta(th, a) <= 1e-8:
            return False
    return True


def pinhole_hfov_deg(width: int, fx: float) -> float:
    """Horizontal FOV (deg) ignoring distortion — interpretive label only."""
    return 2.0 * math.degrees(math.atan(0.5 * float(width) / max(fx, 1e-9)))


def sample_coeffs(style: int, rng: np.random.Generator, fov_band: int) -> List[float]:
    """Five coefficients a1..a5; style selects a distortion family."""
    # Base scales: stronger high-order terms when wider FOV (band up) — more lens correction
    wscale = 0.35 + 0.07 * float(fov_band)

    if style == 0:
        a = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        a[0] += rng.normal(0.0, 0.008)
        a[2] += rng.normal(0.0, 0.002 * wscale)
    elif style == 1:
        # mild barrel (negative curvature in rho vs linear)
        a = np.array([1.0, 0.0, -0.015 * wscale, 0.0, 0.0], dtype=np.float64)
        a[2] += rng.normal(0.0, 0.006 * wscale)
        a[1] += rng.normal(0.0, 0.004 * wscale)
    elif style == 2:
        # mild pincushion
        a = np.array([1.0, 0.0, 0.018 * wscale, 0.0, 0.0], dtype=np.float64)
        a[2] += rng.normal(0.0, 0.005 * wscale)
    elif style == 3:
        # mixed low orders (dataset-like)
        a = np.array(
            [1.0, 0.018 * wscale, -0.012 * wscale, 0.002 * wscale, 0.0],
            dtype=np.float64,
        )
        a += rng.normal(0.0, 0.003, size=5)
    elif style == 4:
        # emphasis on a3,a4
        a = np.array(
            [1.0, 0.01 * wscale, -0.008 * wscale, 0.006 * wscale, -0.001 * wscale],
            dtype=np.float64,
        )
        a += rng.normal(0.0, 0.0025, size=5)
    elif style == 5:
        # fisheye-friendly: rho slightly above theta at large angle (a2>0 helps)
        a = np.array(
            [1.0, 0.04 * wscale, -0.02 * wscale, 0.008 * wscale, -0.002 * wscale],
            dtype=np.float64,
        )
        a += rng.normal(0.0, 0.004, size=5)
    elif style == 6:
        # strong even-order barrel
        a = np.array([1.0, 0.0, -0.028 * wscale, 0.0, 0.004 * wscale], dtype=np.float64)
        a += rng.normal(0.0, 0.003, size=5)
    elif style == 7:
        # wavy / higher-order
        a = np.array(
            [1.0, -0.012 * wscale, 0.015 * wscale, -0.005 * wscale, 0.002 * wscale],
            dtype=np.float64,
        )
        a += rng.normal(0.0, 0.0025, size=5)
    elif style == 8:
        # ultrawide: keep a1 dominant, small stabilising a4,a5
        a = np.array(
            [1.0, 0.055 * wscale, -0.035 * wscale, 0.012 * wscale, -0.003 * wscale],
            dtype=np.float64,
        )
        a += rng.normal(0.0, 0.005, size=5)
    else:
        # style 9: random but bounded walk from identity
        a = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        a += rng.normal(0.0, 0.012 * wscale, size=5)
        a[0] = max(0.55, a[0])

    a = np.clip(a, [-0.12, -0.12, -0.12, -0.12, -0.08], [2.5, 0.12, 0.12, 0.12, 0.08])
    a[0] = max(0.55, float(a[0]))
    return [float(x) for x in a]


def try_calib_roundtrip(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    skew: float,
    fwd: Sequence[float],
) -> bool:
    try:
        from calib_render import CalibCamera, available_models  # type: ignore
    except Exception:
        return True
    if "radial_poly_cam" not in available_models():
        return True
    cam = CalibCamera(
        model_id="radial_poly_cam",
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        skew=skew,
        fwd_coeffs=list(fwd),
        bwd_coeffs=[],
    )
    rng = np.random.default_rng(0)
    for _ in range(40):
        x = rng.normal(0.0, 0.35)
        y = rng.normal(0.0, 0.35)
        z = 1.0 + abs(rng.normal(0.5, 0.2))
        uv = cam.project(np.array([[x, y, z]], dtype=np.float64))
        if np.any(np.isnan(uv)):
            return False
        xyz = cam.unproject(uv)
        if np.any(np.isnan(xyz)):
            return False
        # direction should match up to scale
        v0 = np.array([x, y, z], dtype=np.float64)
        v1 = xyz.flatten()
        v0 /= np.linalg.norm(v0)
        v1 /= np.linalg.norm(v1)
        if np.linalg.norm(v0 - v1) > 0.02:
            return False
    return True


def build_camera_row(
    camera_id: int,
    fov_band: int,
    style: int,
    width: int,
    height: int,
    rng: np.random.Generator,
) -> dict:
    # fx / width ratio: band 0 narrow ... band 9 fisheye
    ratio_lo = [2.6, 2.05, 1.55, 1.12, 0.92, 0.72, 0.58, 0.46, 0.34, 0.24][fov_band]
    ratio_hi = [3.6, 2.55, 1.85, 1.32, 1.08, 0.88, 0.70, 0.56, 0.42, 0.32][fov_band]
    r = ratio_lo + rng.random() * (ratio_hi - ratio_lo)
    fx = float(width) * r

    # fy/fx: aspect of focal lengths (pixel/sensor)
    fy_factors = [1.0, 1.0, 0.98, 1.02, 0.94, 1.06, 0.97, 1.035, 0.92, 1.08]
    base_fyf = fy_factors[style]
    fy = fx * float(base_fyf * (1.0 + rng.normal(0.0, 0.012)))

    # principal point — usually near centre, occasional realistic decenter
    cx = (width - 1) * 0.5 + rng.normal(0.0, 0.012 * width)
    cy = (height - 1) * 0.5 + rng.normal(0.0, 0.012 * height)
    if style in (4, 7, 9):
        cx += rng.normal(0.0, 0.04 * width)
        cy += rng.normal(0.0, 0.04 * height)

    # skew (pixels): stronger in some styles
    sk_mag = 0.008 * fx if style not in (4, 7, 9) else 0.035 * fx
    skew = float(rng.normal(0.0, sk_mag))
    skew = float(np.clip(skew, -0.06 * fx, 0.06 * fx))

    # coeffs with retries
    a: List[float] = [1, 0, 0, 0, 0]
    for attempt in range(80):
        a = sample_coeffs(style, rng, fov_band)
        if coeffs_valid_monotone(a) and try_calib_roundtrip(fx, fy, cx, cy, skew, a):
            break
    else:
        a = [1.0, 0.0, 0.0, 0.0, 0.0]

    hfov = pinhole_hfov_deg(width, fx)
    label = (
        f"band{fov_band}_style{style}_"
        f"{'narrow' if fov_band <= 2 else 'normal' if fov_band <= 5 else 'wide' if fov_band <= 7 else 'fisheye'}"
    )

    return {
        "camera_index": camera_id,
        "image_width_pixels": width,
        "image_height_pixels": height,
        "focal_length_x_pixels": round(fx, 6),
        "focal_length_y_pixels": round(fy, 6),
        "principal_point_x_pixels": round(cx, 6),
        "principal_point_y_pixels": round(cy, 6),
        "skew_pixels": round(skew, 6),
        "radial_poly_forward_a1": round(a[0], 9),
        "radial_poly_forward_a2": round(a[1], 9),
        "radial_poly_forward_a3": round(a[2], 9),
        "radial_poly_forward_a4": round(a[3], 9),
        "radial_poly_forward_a5": round(a[4], 9),
        "field_of_view_stratum_index": fov_band,
        "intrinsic_variation_profile_id": style,
        "approx_horizontal_fov_deg_thin_lens": round(hfov, 3),
        "aspect_ratio_width_over_height": round(width / max(height, 1), 4),
        "focal_length_ratio_y_over_x": round(fy / max(fx, 1e-9), 6),
        "profile_label": label,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("Optional:")[0].strip())
    ap.add_argument(
        "--out",
        type=Path,
        default=_REPO_ROOT
        / "tests/test_images/synthetic/radial_poly_gt_intrinsics_100.csv",
        help="Output CSV path.",
    )
    ap.add_argument("--seed", type=int, default=42, help="RNG seed (reproducible).")
    args = ap.parse_args()

    resolutions: List[Tuple[int, int]] = [
        (3840, 2160),
        (1920, 1080),
        (2560, 1080),
        (1600, 1200),
        (1280, 1024),
        (1024, 1024),
        (800, 600),
        (4096, 2160),
        (1920, 1200),
        (2048, 1536),
    ]

    rng = np.random.default_rng(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "camera_index",
        "image_width_pixels",
        "image_height_pixels",
        "focal_length_x_pixels",
        "focal_length_y_pixels",
        "principal_point_x_pixels",
        "principal_point_y_pixels",
        "skew_pixels",
        "radial_poly_forward_a1",
        "radial_poly_forward_a2",
        "radial_poly_forward_a3",
        "radial_poly_forward_a4",
        "radial_poly_forward_a5",
        "field_of_view_stratum_index",
        "intrinsic_variation_profile_id",
        "approx_horizontal_fov_deg_thin_lens",
        "aspect_ratio_width_over_height",
        "focal_length_ratio_y_over_x",
        "profile_label",
    ]

    rows: List[dict] = []
    for i in range(100):
        fov_band = i % 10
        style = i // 10
        w, h = resolutions[style % len(resolutions)]
        # slight per-camera jitter on resolution for a few indices (realistic SKU variants)
        if i % 17 == 3:
            w = int(round(w * (0.95 + 0.06 * rng.random())))
            h = int(round(h * (0.95 + 0.06 * rng.random())))
        row = build_camera_row(i, fov_band, style, w, h, rng)
        rows.append(row)

    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.out.resolve()}")


if __name__ == "__main__":
    main()

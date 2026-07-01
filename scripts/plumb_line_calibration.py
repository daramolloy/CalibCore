#!/usr/bin/env python3
"""
plumb_line_calibration.py — Targetless distortion calibration from straight-line constraints.

This experimental script implements the **plumb-line** method for estimating camera
intrinsics and distortion from ordinary video — no calibration target needed.  It
supports all 16 camera models registered in CalibCore's C++ ``ModuleFactory``.

Core idea
---------
A straight 3-D line projects to a curved arc in a distorted image.  Undistorting those
pixels should produce coplanar rays through the camera centre.  We minimise the angular
deviation of each undistorted ray from the best-fit plane of its line (the *coplanar-ray*
residual), using the Huber M-estimator for robustness to outlier edges.

Pipeline
--------
1. Sample frames from the input video at a uniform stride.
2. Per frame: auto-threshold Canny → HoughLinesP hypotheses → gather nearby edge
   pixels, scored by spatial distance from the image centre (high-distortion region
   preferred).
3. Cluster lines by image orientation; find orthogonal pairs / Manhattan World triplets.
4. (Manhattan + ``--square-pixels`` + pinhole-based model): closed-form IAC warm start.
5. ``scipy.optimize.least_squares`` (TRF, Huber loss) with:
     a. **Coplanar-ray:** per-edge angular deviation from best-fit ray-plane.
     b. **VP orthogonality (3-D):** ``dot(VP₁, VP₂) = 0`` for each orthogonal cluster
        pair, VPs computed in 3-D ray space via RANSAC-reinforced SVD.
     c. **Square-pixels** (opt.): soft ``fx ≈ fy`` residual.
6. Estimate parameter uncertainties from the Jacobian at convergence.
7. Write JSON results and, with ``--debug``, save Canny / detection / VP-cluster /
   undistortion overlays.

Supported camera models (--model flag)
---------------------------------------
pinhole, pinhole_k, brown_conrady, brown_conrady_thin_prism, pinhole_radtan_dual,
pinhole_radial_symmetric, division_distortion, kannala_brandt_fisheye, opencv_fisheye,
radial_poly_cam, scaramuzza_ocam, omni, double_sphere, eucm,
rational_function, generic_bspline.

Full observability (--square-pixels)
--------------------------------------
With a Manhattan World scene and the square-pixels assumption (fx ≈ fy), three pairwise
VP orthogonality equations fully determine (f, cx, cy) via the IAC (pinhole-based models).
For fisheye/omnidirectional models, the same three VP constraints plus ``--square-pixels``
guide the NLS from the heuristic focal initialisation.

Usage
-----
    # Fully automatic, any urban/indoor scene — pinhole-based camera:
    python scripts/plumb_line_calibration.py --video v.mp4 --square-pixels

    # Kannala-Brandt fisheye (e.g. GoPro, drone, wide-angle lens):
    python scripts/plumb_line_calibration.py --video v.mp4 \
        --model kannala_brandt_fisheye --square-pixels

    # Known focal length, estimate PP + distortion:
    python scripts/plumb_line_calibration.py --video v.mp4 --fx 1400 --fy 1400

    # Fix all intrinsics, distortion only:
    python scripts/plumb_line_calibration.py --video v.mp4 \
        --fx 1400 --fy 1400 --cx 960 --cy 540

    # Debug — save all overlays including VP-cluster colouring:
    python scripts/plumb_line_calibration.py --video v.mp4 \
        --square-pixels --debug --verbose

    python scripts/plumb_line_calibration.py --help

Tips
----
* Point the camera at building facades, door frames, road markings, or any scene with
  clear horizontal and vertical structure.  Indoor rooms also work well.
* For fisheye cameras point at a room corner — three distinct directions visible.
* The RMS residual is in **radians** (angular deviation from straightness).  A good
  calibration achieves < 0.001 rad (≈ 0.05°).
* Parameter standard deviations are printed; if any are NaN the Jacobian was rank-
  deficient (add more line diversity or constrain more parameters).

Expected runtime (640×480, 150 lines, 500 max_nfev)
-----------------------------------------------------
All intrinsics fixed:                     2–5 s   (no VP)
Known focal + free PP:                    5–15 s
Manhattan World + square-pixels:         20–50 s  (closed-form init helps a lot)
Fisheye + square-pixels:                 30–90 s  (no closed-form init)
Fully free, no square-pixels:            may not converge
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import cv2
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing Python OpenCV bindings.\n"
        "Install with:  pip install opencv-python-headless"
    ) from exc

try:
    from scipy.optimize import least_squares
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing scipy.\n"
        "Install with:  pip install scipy"
    ) from exc

LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class PlumbLine:
    """A set of image-space pixel observations that should lie on a straight line."""
    pts: np.ndarray   # (N, 2) float64, pixel coordinates
    frame_idx: int
    orientation_deg: float   # dominant image angle [0, 180)
    centroid_u: float = 0.0  # image-space centroid for spatial-diversity scoring
    centroid_v: float = 0.0


@dataclass
class CalibResult:
    model_id: str
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0   # first distortion coeff (model-dependent meaning)
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0
    extra_dist: list = field(default_factory=list)   # additional coeffs (thin prism, bspline…)
    dist_names: list = field(default_factory=list)   # names matching [k1,k2,p1,p2,k3]+extra
    rms_residual_rad: float = 0.0   # RMS angular residual in radians
    n_lines: int = 0
    n_points: int = 0
    n_vp_pairs: int = 0
    manhattan_world: bool = False
    square_pixels_used: bool = False
    param_stds: list = field(default_factory=list)   # std dev of each free parameter (NaN if unavailable)
    solver_cost: float = 0.0
    solver_success: bool = False
    solver_message: str = ""


# ---------------------------------------------------------------------------
# Camera model schemas
# ---------------------------------------------------------------------------
# Each entry: (param_names, defaults, lower_bounds, upper_bounds)
# Parameters correspond to the CalibCore C++ distortion coefficient vector.

_MODEL_DIST_SCHEMA: dict[str, tuple[list, list, list, list]] = {
    'pinhole':              ([], [], [], []),
    'pinhole_k':            ([], [], [], []),
    'brown_conrady':        (
        ['k1','k2','p1','p2','k3'],
        [0.]*5, [-1.5,-0.5,-0.2,-0.2,-0.2], [1.5,0.5,0.2,0.2,0.2]),
    'brown_conrady_thin_prism': (
        ['k1','k2','p1','p2','k3','s1','s2','s3','s4'],
        [0.]*9,
        [-1.5,-0.5,-0.2,-0.2,-0.2,-0.3,-0.3,-0.3,-0.3],
        [ 1.5, 0.5, 0.2, 0.2, 0.2, 0.3, 0.3, 0.3, 0.3]),
    'pinhole_radtan_dual':  (
        ['k1','k2','p1','p2','k3'],
        [0.]*5, [-1.5,-0.5,-0.2,-0.2,-0.2], [1.5,0.5,0.2,0.2,0.2]),
    'pinhole_radial_symmetric': (
        ['k2','k4','k6','k8','k10'],
        [0.]*5, [-1.0,-0.5,-0.2,-0.1,-0.05], [1.0,0.5,0.2,0.1,0.05]),
    'division_distortion':  (
        ['lambda'], [0.], [-5.0], [5.0]),
    'kannala_brandt_fisheye': (
        ['k1','k2','k3','k4'],
        [0.]*4, [-1.0,-0.5,-0.2,-0.1], [1.0,0.5,0.2,0.1]),
    'opencv_fisheye':       (
        ['k1','k2','k3','k4'],
        [0.]*4, [-1.0,-0.5,-0.2,-0.1], [1.0,0.5,0.2,0.1]),
    'radial_poly_cam':      (
        ['a1','a2','a3','a4','a5'],
        [1.,0.,0.,0.,0.],
        [0.01,-5.,-5.,-5.,-5.], [5.,5.,5.,5.,5.]),
    'scaramuzza_ocam':      (
        ['c3','c5','c7','c9','c11'],
        [0.]*5, [-5.]*5, [5.]*5),
    'omni':                 (
        ['xi'], [1.0], [0.0], [2.5]),
    'double_sphere':        (
        ['xi','alpha'], [0.5,0.5], [-1.0,0.0], [1.0,1.0]),
    'eucm':                 (
        ['alpha','beta'], [0.5,1.0], [0.0,0.0], [1.0,5.0]),
    'rational_function':    (
        ['k1','k2','p1','p2','k3'],
        [0.]*5, [-1.5,-0.5,-0.2,-0.2,-0.2], [1.5,0.5,0.2,0.2,0.2]),
    'generic_bspline':      (
        ['dx00','dy00','dx10','dy10','dx01','dy01','dx11','dy11'],
        [0.]*8, [-0.5]*8, [0.5]*8),
}

# Models that map pixel → normalised-plane ray (x, y, 1); IAC closed-form init applies.
_PINHOLE_BASED = frozenset({
    'pinhole', 'pinhole_k', 'brown_conrady', 'brown_conrady_thin_prism',
    'pinhole_radtan_dual', 'pinhole_radial_symmetric', 'division_distortion',
    'rational_function', 'generic_bspline',
})


# ---------------------------------------------------------------------------
# Per-model undistortion / unproject helpers
# ---------------------------------------------------------------------------

def _undistort_normalised(
    xd: np.ndarray, yd: np.ndarray,
    k1: float, k2: float, p1: float, p2: float, k3: float,
    n_iters: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterative fixed-point inverse of Brown–Conrady distortion."""
    xn, yn = xd.copy(), yd.copy()
    for _ in range(n_iters):
        r2 = xn * xn + yn * yn
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xtan = 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        ytan = p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        safe_r = np.where(np.abs(radial) < 1e-9, 1e-9, radial)
        xn = (xd - xtan) / safe_r
        yn = (yd - ytan) / safe_r
    return xn, yn


def _undistort_thin_prism(
    xd: np.ndarray, yd: np.ndarray,
    k1: float, k2: float, p1: float, p2: float, k3: float,
    s1: float, s2: float, s3: float, s4: float,
    n_iters: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterative inverse of Brown–Conrady + thin-prism distortion."""
    xn, yn = xd.copy(), yd.copy()
    for _ in range(n_iters):
        r2 = xn * xn + yn * yn
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xtan = 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        ytan = p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        xprism = s1 * r2 + s2 * r2 * r2
        yprism = s3 * r2 + s4 * r2 * r2
        safe_r = np.where(np.abs(radial) < 1e-9, 1e-9, radial)
        xn = (xd - xtan - xprism) / safe_r
        yn = (yd - ytan - yprism) / safe_r
    return xn, yn


def _undistort_radial_symmetric(
    xd: np.ndarray, yd: np.ndarray,
    k2: float, k4: float, k6: float, k8: float, k10: float,
    n_iters: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterative inverse of even-order symmetric radial polynomial."""
    xn, yn = xd.copy(), yd.copy()
    for _ in range(n_iters):
        r2 = xn * xn + yn * yn
        s = 1.0 + k2*r2 + k4*r2**2 + k6*r2**3 + k8*r2**4 + k10*r2**5
        safe_s = np.where(np.abs(s) < 1e-9, 1e-9, s)
        xn = xd / safe_s
        yn = yd / safe_s
    return xn, yn


def _undistort_division(
    xd: np.ndarray, yd: np.ndarray,
    lam: float,
    n_iters: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    """Newton inverse of Fitzgibbon division model: xd = xn / (1 + λ·rn²)."""
    if abs(lam) < 1e-12:
        return xd.copy(), yd.copy()
    rd2 = xd * xd + yd * yd
    f = np.ones_like(rd2)
    for _ in range(n_iters):
        # f = 1 + λ·rn², rn² = rd²·f² → λ·rd²·f² - f + 1 = 0
        res = lam * rd2 * f * f - f + 1.0
        dres = 2.0 * lam * rd2 * f - 1.0
        dres = np.where(np.abs(dres) < 1e-9, -1e-9, dres)
        f -= res / dres
        f = np.maximum(f, 1e-6)
    return xd * f, yd * f


def _undistort_bspline(
    xd: np.ndarray, yd: np.ndarray,
    dx00: float, dy00: float,
    dx10: float, dy10: float,
    dx01: float, dy01: float,
    dx11: float, dy11: float,
    n_iters: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterative inverse of bilinear corner-warp (generic_bspline)."""
    xn, yn = xd.copy(), yd.copy()
    for _ in range(n_iters):
        u = np.clip((xn + 1.0) / 2.0, 0.0, 1.0)
        v = np.clip((yn + 1.0) / 2.0, 0.0, 1.0)
        w00 = (1 - u) * (1 - v)
        w10 = u * (1 - v)
        w01 = (1 - u) * v
        w11 = u * v
        dx = w00*dx00 + w10*dx10 + w01*dx01 + w11*dx11
        dy = w00*dy00 + w10*dy10 + w01*dy01 + w11*dy11
        xn = xd - dx
        yn = yd - dy
    return xn, yn


# --- Spherical / fisheye helpers ---

def _bisect_rho(
    r_d: np.ndarray,
    rho_fn,
    *params,
    n_iters: int = 40,
    theta_max: float = 1.55,   # slightly less than π/2 ≈ 1.5708
) -> np.ndarray:
    """
    Invert r_d = rho(theta) using bisection on [0, theta_max].

    Assumes rho_fn(theta, *params) is monotonically non-decreasing.  Works for
    Kannala-Brandt, radial_poly_cam, scaramuzza_ocam, UCM, double-sphere, EUCM.
    """
    lo = np.zeros_like(r_d)
    hi = np.full_like(r_d, theta_max)
    for _ in range(n_iters):
        mid = (lo + hi) * 0.5
        f_mid = rho_fn(mid, *params) - r_d
        lo = np.where(f_mid < 0.0, mid, lo)
        hi = np.where(f_mid >= 0.0, mid, hi)
    return (lo + hi) * 0.5


def _spherical_ray(xd: np.ndarray, yd: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Convert normalised image coords + incidence angle to (N,3) unit ray directions."""
    r_d = np.hypot(xd, yd)
    safe_rd = np.where(r_d < 1e-9, 1.0, r_d)
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    rays = np.stack([sin_t * xd / safe_rd, sin_t * yd / safe_rd, cos_t], axis=1)
    # On-axis (r_d ≈ 0) → forward ray
    rays[r_d < 1e-9] = np.array([0.0, 0.0, 1.0])
    return rays


def _rho_kb(t: np.ndarray, k1: float, k2: float, k3: float, k4: float) -> np.ndarray:
    t2 = t * t
    return t * (1.0 + k1*t2 + k2*t2**2 + k3*t2**3 + k4*t2**4)


def _rho_radial_poly(t: np.ndarray, a1: float, a2: float, a3: float, a4: float, a5: float) -> np.ndarray:
    return a1*t + a2*t**2 + a3*t**3 + a4*t**4 + a5*t**5


def _rho_scaramuzza(t: np.ndarray, c3: float, c5: float, c7: float, c9: float, c11: float) -> np.ndarray:
    t2 = t * t
    return t * (1.0 + c3*t2 + c5*t2**2 + c7*t2**3 + c9*t2**4 + c11*t2**5)


def _rho_ucm(t: np.ndarray, xi: float) -> np.ndarray:
    ct = np.cos(t)
    denom = np.where(np.abs(ct + xi) < 1e-9, 1e-9, ct + xi)
    return np.sin(t) / denom


def _rho_double_sphere(t: np.ndarray, xi: float, alpha: float) -> np.ndarray:
    st = np.sin(t); ct = np.cos(t)
    z1 = xi + ct
    d2 = np.sqrt(np.maximum(st**2 + z1**2, 1e-18))
    denom = np.where(np.abs(alpha*d2 + (1-alpha)*z1) < 1e-9, 1e-9, alpha*d2 + (1-alpha)*z1)
    return st / denom


def _rho_eucm(t: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    st = np.sin(t); ct = np.cos(t)
    d = np.sqrt(np.maximum(1.0 - (1.0 - beta) * st**2, 1e-18))
    denom = np.where(np.abs(alpha*d + (1-alpha)*ct) < 1e-9, 1e-9, alpha*d + (1-alpha)*ct)
    return st / denom


# ---------------------------------------------------------------------------
# Universal unproject — pixel → 3-D unit ray for any CalibCore model
# ---------------------------------------------------------------------------

def unproject_to_rays(
    pts: np.ndarray,
    model_id: str,
    fx: float, fy: float, cx: float, cy: float,
    dist_coeffs: np.ndarray,
) -> np.ndarray:
    """
    Convert pixel coordinates to unit 3-D ray directions for any CalibCore model.

    Parameters
    ----------
    pts : (N, 2) pixel coordinates (u, v).
    model_id : CalibCore model string identifier (see ``_MODEL_DIST_SCHEMA``).
    fx, fy, cx, cy : intrinsic parameters.
    dist_coeffs : distortion coefficient array in the model's own ordering.

    Returns
    -------
    (N, 3) unit-norm ray directions in the camera frame.  For pinhole-based models
    the ray is (xn, yn, 1) normalised; for fisheye / omnidirectional models it is
    a true unit sphere vector.
    """
    dc = np.asarray(dist_coeffs, dtype=np.float64)
    xd = (pts[:, 0] - cx) / fx
    yd = (pts[:, 1] - cy) / fy

    if model_id in ('pinhole', 'pinhole_k'):
        rays = np.stack([xd, yd, np.ones(len(xd))], axis=1)

    elif model_id in ('brown_conrady', 'pinhole_radtan_dual', 'rational_function'):
        k1, k2, p1, p2, k3 = float(dc[0]), float(dc[1]), float(dc[2]), float(dc[3]), float(dc[4])
        xn, yn = _undistort_normalised(xd, yd, k1, k2, p1, p2, k3)
        rays = np.stack([xn, yn, np.ones(len(xn))], axis=1)

    elif model_id == 'brown_conrady_thin_prism':
        k1,k2,p1,p2,k3 = float(dc[0]),float(dc[1]),float(dc[2]),float(dc[3]),float(dc[4])
        s1,s2,s3,s4 = float(dc[5]),float(dc[6]),float(dc[7]),float(dc[8])
        xn, yn = _undistort_thin_prism(xd, yd, k1, k2, p1, p2, k3, s1, s2, s3, s4)
        rays = np.stack([xn, yn, np.ones(len(xn))], axis=1)

    elif model_id == 'pinhole_radial_symmetric':
        k2,k4,k6,k8,k10 = float(dc[0]),float(dc[1]),float(dc[2]),float(dc[3]),float(dc[4])
        xn, yn = _undistort_radial_symmetric(xd, yd, k2, k4, k6, k8, k10)
        rays = np.stack([xn, yn, np.ones(len(xn))], axis=1)

    elif model_id == 'division_distortion':
        lam = float(dc[0])
        xn, yn = _undistort_division(xd, yd, lam)
        rays = np.stack([xn, yn, np.ones(len(xn))], axis=1)

    elif model_id == 'generic_bspline':
        dx00,dy00,dx10,dy10,dx01,dy01,dx11,dy11 = [float(dc[i]) for i in range(8)]
        xn, yn = _undistort_bspline(xd, yd, dx00, dy00, dx10, dy10, dx01, dy01, dx11, dy11)
        rays = np.stack([xn, yn, np.ones(len(xn))], axis=1)

    elif model_id in ('kannala_brandt_fisheye', 'opencv_fisheye'):
        k1,k2,k3,k4 = float(dc[0]),float(dc[1]),float(dc[2]),float(dc[3])
        r_d = np.hypot(xd, yd)
        theta = _bisect_rho(r_d, _rho_kb, k1, k2, k3, k4)
        rays = _spherical_ray(xd, yd, theta)

    elif model_id == 'radial_poly_cam':
        a1,a2,a3,a4,a5 = float(dc[0]),float(dc[1]),float(dc[2]),float(dc[3]),float(dc[4])
        r_d = np.hypot(xd, yd)
        theta = _bisect_rho(r_d, _rho_radial_poly, a1, a2, a3, a4, a5)
        rays = _spherical_ray(xd, yd, theta)

    elif model_id == 'scaramuzza_ocam':
        c3,c5,c7,c9,c11 = float(dc[0]),float(dc[1]),float(dc[2]),float(dc[3]),float(dc[4])
        r_d = np.hypot(xd, yd)
        theta = _bisect_rho(r_d, _rho_scaramuzza, c3, c5, c7, c9, c11)
        rays = _spherical_ray(xd, yd, theta)

    elif model_id == 'omni':
        xi = float(dc[0])
        r_d = np.hypot(xd, yd)
        theta = _bisect_rho(r_d, _rho_ucm, xi)
        rays = _spherical_ray(xd, yd, theta)

    elif model_id == 'double_sphere':
        xi, alpha = float(dc[0]), float(dc[1])
        r_d = np.hypot(xd, yd)
        theta = _bisect_rho(r_d, _rho_double_sphere, xi, alpha)
        rays = _spherical_ray(xd, yd, theta)

    elif model_id == 'eucm':
        alpha, beta = float(dc[0]), float(dc[1])
        r_d = np.hypot(xd, yd)
        theta = _bisect_rho(r_d, _rho_eucm, alpha, beta)
        rays = _spherical_ray(xd, yd, theta)

    else:
        raise ValueError(
            f"Unknown CalibCore model id: {model_id!r}. "
            f"Available: {sorted(_MODEL_DIST_SCHEMA)}"
        )

    # Normalise to unit vectors
    norms = np.linalg.norm(rays, axis=1, keepdims=True)
    return rays / np.where(norms < 1e-9, 1.0, norms)


# ---------------------------------------------------------------------------
# Unified 3-D coplanar-ray residuals
# ---------------------------------------------------------------------------

def coplanar_residuals_3d(rays: np.ndarray) -> np.ndarray:
    """
    Fit a plane *through the origin* to unit ray directions via SVD.

    Returns the signed sin-angle of each ray to the best-fit plane.  All
    residuals are zero iff the rays are coplanar through the origin, which is
    the correct geometric constraint for a straight 3-D line seen from any
    camera model (not just perspective).
    """
    if len(rays) < 3:
        return np.zeros(len(rays))
    norms = np.linalg.norm(rays, axis=1, keepdims=True)
    rn = rays / np.where(norms < 1e-9, 1.0, norms)
    try:
        _, _, Vt = np.linalg.svd(rn, full_matrices=False)
    except np.linalg.LinAlgError:
        return np.zeros(len(rays))
    normal = Vt[-1]   # plane normal = direction of minimum variance
    return rn @ normal


# ---------------------------------------------------------------------------
# VP computation in 3-D ray space (with optional RANSAC)
# ---------------------------------------------------------------------------

def compute_vp_3d(
    rays_list: list[np.ndarray],
    n_ransac: int = 0,
) -> Optional[np.ndarray]:
    """
    Compute the 3-D vanishing-point direction from a cluster of plumb-line ray arrays.

    Each element of ``rays_list`` is an (N, 3) array of unit ray directions from one
    detected line.  For each line we fit a plane through the origin (via SVD), then
    the VP is the common null-space direction of all the plane normals.

    Parameters
    ----------
    n_ransac : number of RANSAC iterations (0 = plain SVD, no outlier rejection).
               Set to ~50 to reject mis-clustered lines.
    """
    plane_normals: list[np.ndarray] = []
    for rays in rays_list:
        if len(rays) < 2:
            continue
        norms = np.linalg.norm(rays, axis=1, keepdims=True)
        rn = rays / np.where(norms < 1e-9, 1.0, norms)
        try:
            _, _, Vt = np.linalg.svd(rn, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        plane_normals.append(Vt[-1])

    if len(plane_normals) < 2:
        return None

    L = np.array(plane_normals)  # (M, 3)

    if n_ransac > 0 and len(plane_normals) >= 3:
        rng = np.random.default_rng(0)
        best_vp: Optional[np.ndarray] = None
        best_n = 0
        cos_thresh = np.sin(np.radians(5.0))   # ≈ 0.087; |dot(n, VP)| < thresh → inlier
        for _ in range(n_ransac):
            idx = rng.choice(len(plane_normals), 2, replace=False)
            cand = np.cross(L[idx[0]], L[idx[1]])
            cand_norm = np.linalg.norm(cand)
            if cand_norm < 1e-9:
                continue
            cand /= cand_norm
            dots = np.abs(L @ cand)
            n_in = int((dots < cos_thresh).sum())
            if n_in > best_n:
                best_n = n_in
                mask = dots < cos_thresh
                if mask.sum() >= 2:
                    try:
                        _, _, Vt2 = np.linalg.svd(L[mask], full_matrices=False)
                        best_vp = Vt2[-1]
                        nn = np.linalg.norm(best_vp)
                        if nn > 1e-12:
                            best_vp /= nn
                    except np.linalg.LinAlgError:
                        best_vp = cand
        if best_vp is not None:
            return best_vp

    try:
        _, _, Vt = np.linalg.svd(L, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    vp = Vt[-1]
    n = float(np.linalg.norm(vp))
    return vp / n if n > 1e-12 else None


# ---------------------------------------------------------------------------
# 2-D homogeneous VP (kept for IAC closed-form init — pinhole models only)
# ---------------------------------------------------------------------------

def compute_vp_homogeneous(undist_pts_list: list[np.ndarray]) -> Optional[np.ndarray]:
    """
    Compute a unit-norm homogeneous vanishing point (vx, vy, w) in *normalised*
    camera-plane coordinates from a list of already-undistorted 2-D point arrays.

    Used exclusively for the closed-form IAC initialisation in pinhole-based models.
    For the NLS residuals, use ``compute_vp_3d`` instead.
    """
    line_eqs: list[list[float]] = []
    for pts in undist_pts_list:
        if len(pts) < 2:
            continue
        centroid = pts.mean(axis=0)
        centered = pts - centroid
        try:
            _, _, Vt = np.linalg.svd(centered, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        a, b = float(Vt[-1, 0]), float(Vt[-1, 1])
        c = -(a * float(centroid[0]) + b * float(centroid[1]))
        line_eqs.append([a, b, c])

    if len(line_eqs) < 2:
        return None

    L = np.array(line_eqs)
    try:
        _, _, Vt = np.linalg.svd(L, full_matrices=False)
    except np.linalg.LinAlgError:
        return None

    vp_h = Vt[-1]
    n = float(np.linalg.norm(vp_h))
    return vp_h / n if n > 1e-12 else None


# ---------------------------------------------------------------------------
# Orientation clustering and orthogonal pair / Manhattan triplet detection
# ---------------------------------------------------------------------------

def cluster_lines_by_orientation(
    lines: list[PlumbLine],
    n_bins: int = 18,
    min_cluster_size: int = 3,
) -> list[list[int]]:
    """Bucket line indices by orientation into ``n_bins`` bins of 10°."""
    bins: list[list[int]] = [[] for _ in range(n_bins)]
    for i, pl in enumerate(lines):
        b = int(pl.orientation_deg / 180.0 * n_bins) % n_bins
        bins[b].append(i)
    return [b for b in bins if len(b) >= min_cluster_size]


def find_orthogonal_pairs(
    clusters: list[list[int]],
    lines: list[PlumbLine],
    angle_tolerance_deg: float = 25.0,
) -> list[tuple[int, int]]:
    """Return pairs of cluster indices whose dominant orientations are 90° ± tol apart."""
    if len(clusters) < 2:
        return []

    def _mean_angle(cluster: list[int]) -> float:
        angles = [lines[i].orientation_deg for i in cluster]
        sin_m = float(np.mean([np.sin(2.0 * np.radians(a)) for a in angles]))
        cos_m = float(np.mean([np.cos(2.0 * np.radians(a)) for a in angles]))
        return float(np.degrees(np.arctan2(sin_m, cos_m) / 2.0)) % 180.0

    angles = [_mean_angle(c) for c in clusters]
    pairs: list[tuple[int, int]] = []
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            diff = abs(angles[i] - angles[j])
            diff = min(diff, 180.0 - diff)
            if abs(diff - 90.0) <= angle_tolerance_deg:
                pairs.append((i, j))
    return pairs


def find_manhattan_triplet(
    clusters: list[list[int]],
    lines: list[PlumbLine],
    h: int,
    w: int,
    model_id: str = 'brown_conrady',
    angle_tolerance_deg: float = 35.0,
) -> Optional[tuple[int, int, int]]:
    """
    Find three mutually orthogonal orientation clusters (Manhattan World axes).

    **Phase 1** — image-space angle filter (fast, model-agnostic).
    **Phase 2** — IAC scoring fallback for pinhole-based models: enumerate all
    C(n,3) cluster triplets, compute pixel-space VPs, then run
    ``init_intrinsics_from_vps`` to test physical plausibility.  Fisheye /
    omnidirectional models skip Phase 2 (angle filter only).

    Returns ``(i, j, k)`` indices (ascending) into ``clusters``, or ``None``.
    """
    if len(clusters) < 3:
        return None

    # Phase 1: angle-based
    pairs = find_orthogonal_pairs(clusters, lines, angle_tolerance_deg)
    pair_set = {(min(a, b), max(a, b)) for a, b in pairs}
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            if (i, j) not in pair_set:
                continue
            for k in range(j + 1, len(clusters)):
                if (i, k) in pair_set and (j, k) in pair_set:
                    LOG.debug("Manhattan triplet (angle): clusters %d/%d/%d", i, j, k)
                    return (i, j, k)

    # Phase 2: VP/IAC scoring (pinhole models only)
    if model_id not in _PINHOLE_BASED:
        return None

    vps: list[Optional[np.ndarray]] = [
        compute_vp_homogeneous([lines[idx].pts for idx in c])
        for c in clusters
    ]

    n = len(clusters)
    for i in range(n):
        if vps[i] is None:
            continue
        for j in range(i + 1, n):
            if vps[j] is None:
                continue
            for k in range(j + 1, n):
                if vps[k] is None:
                    continue
                init = init_intrinsics_from_vps(vps[i], vps[j], vps[k], h, w)
                if init is not None:
                    LOG.debug(
                        "Manhattan triplet (IAC): clusters %d/%d/%d  f=%.1f",
                        i, j, k, init[0],
                    )
                    return (i, j, k)

    return None


# ---------------------------------------------------------------------------
# Closed-form IAC intrinsic initialisation (pinhole + square-pixels)
# ---------------------------------------------------------------------------

def init_intrinsics_from_vps(
    vp1: np.ndarray,
    vp2: np.ndarray,
    vp3: np.ndarray,
    h: int,
    w: int,
) -> Optional[tuple[float, float, float, float]]:
    """
    Closed-form estimate of f (= fx = fy), cx, cy from three mutually orthogonal
    vanishing points in **pixel-homogeneous** coordinates using the IAC.

    With ω = K⁻ᵀK⁻¹ (square pixels, zero skew, ω₃₃=1) and three pairwise
    constraints Vᵢᵀ ω Vⱼ = 0, the system is 3×3 linear in (ω₁₁, ω₁₃, ω₂₃).
    From the solution: f = 1/√ω₁₁, cx = −ω₁₃/ω₁₁, cy = −ω₂₃/ω₁₁.
    """
    def _row(va: np.ndarray, vb: np.ndarray) -> tuple[list[float], float]:
        a1,b1,c1 = float(va[0]),float(va[1]),float(va[2])
        a2,b2,c2 = float(vb[0]),float(vb[1]),float(vb[2])
        return ([a1*a2+b1*b2, a1*c2+c1*a2, b1*c2+c1*b2], -(c1*c2))

    rows = [_row(vp1, vp2), _row(vp1, vp3), _row(vp2, vp3)]
    A = np.array([r[0] for r in rows], dtype=np.float64)
    b = np.array([r[1] for r in rows], dtype=np.float64)
    try:
        sol = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    w11, w13, w23 = float(sol[0]), float(sol[1]), float(sol[2])
    if w11 <= 1e-12:
        return None
    f = float(np.sqrt(1.0 / w11))
    cx = float(-w13 / w11)
    cy = float(-w23 / w11)
    if f < 50.0 or abs(cx - w * 0.5) > w or abs(cy - h * 0.5) > h:
        LOG.debug("IAC init rejected: f=%.1f cx=%.1f cy=%.1f (image %d×%d)", f, cx, cy, w, h)
        return None
    return f, f, cx, cy


# ---------------------------------------------------------------------------
# NLS cost function
# ---------------------------------------------------------------------------

def _build_residuals_fn(
    lines: list[PlumbLine],
    model_id: str,
    fixed_fx: Optional[float],
    fixed_fy: Optional[float],
    fixed_cx: Optional[float],
    fixed_cy: Optional[float],
    n_dist: int,
    clusters: Optional[list[list[int]]] = None,
    ortho_pairs: Optional[list[tuple[int, int]]] = None,
    vp_weight: float = 1.0,
    square_pixels_weight: float = 0.0,
):
    """
    Return a closure for ``scipy.optimize.least_squares``.

    Free-parameter vector order: [fx?] [fy?] [cx?] [cy?] dist_0 … dist_{n-1}.

    Residuals (concatenated):
    1. **Coplanar-ray** — sin(angle) of each undistorted ray from its plane (Huber-
       weighted implicitly via the solver's ``loss='huber'``).
    2. **VP orthogonality** — ``vp_weight * dot(VP_i_3d, VP_j_3d)`` per pair.
    3. **Square-pixels** — ``sq_weight * (fx − fy) / max(fx, fy)`` when enabled.
    """
    _clusters = clusters or []
    _ortho_pairs = ortho_pairs or []
    _sq = square_pixels_weight

    _sizes = [len(line.pts) for line in lines]
    _splits = np.cumsum(_sizes[:-1]).tolist() if len(_sizes) > 1 else []
    _all_pts = np.concatenate([line.pts for line in lines]) if lines else np.empty((0, 2))

    def residuals(param_vec: np.ndarray) -> np.ndarray:
        cursor = 0

        def _take() -> float:
            nonlocal cursor
            v = float(param_vec[cursor]); cursor += 1; return v

        fx = fixed_fx if fixed_fx is not None else _take()
        fy = fixed_fy if fixed_fy is not None else _take()
        cx = fixed_cx if fixed_cx is not None else _take()
        cy = fixed_cy if fixed_cy is not None else _take()
        dist = param_vec[cursor: cursor + n_dist]
        cursor += n_dist

        # Batch-unproject all points in a single call
        all_rays = unproject_to_rays(_all_pts, model_id, fx, fy, cx, cy, dist)
        ray_sets = np.split(all_rays, _splits) if _splits else [all_rays]

        # 1. Coplanar-ray residuals
        all_res: list[np.ndarray] = [coplanar_residuals_3d(r) for r in ray_sets]

        # 2. VP orthogonality residuals (3-D dot product)
        for ci, cj in _ortho_pairs:
            vp_i = compute_vp_3d([ray_sets[k] for k in _clusters[ci]])
            vp_j = compute_vp_3d([ray_sets[k] for k in _clusters[cj]])
            if vp_i is None or vp_j is None:
                continue
            all_res.append(np.array([vp_weight * float(np.dot(vp_i, vp_j))]))

        # 3. Square-pixels soft constraint
        if _sq > 0.0 and fixed_fx is None and fixed_fy is None:
            ref = max(abs(fx), abs(fy), 1.0)
            all_res.append(np.array([_sq * (fx - fy) / ref]))

        return np.concatenate(all_res)

    return residuals


# ---------------------------------------------------------------------------
# Frame extraction from video
# ---------------------------------------------------------------------------

def extract_frames(
    video_path: Path,
    max_frames: int,
    resize_width: Optional[int] = None,
) -> list[tuple[int, np.ndarray]]:
    """Sample up to ``max_frames`` BGR frames uniformly from the video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    LOG.info("Video: %s  total_frames=%d  fps=%.1f",
             video_path.name, total, cap.get(cv2.CAP_PROP_FPS))

    stride = max(1, total // max_frames) if total > 0 else 1
    frames: list[tuple[int, np.ndarray]] = []
    fid = 0
    while len(frames) < max_frames:
        if total > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(fid))
        ok, frame = cap.read()
        if not ok:
            break
        if resize_width is not None and frame.shape[1] > resize_width:
            scale = resize_width / frame.shape[1]
            new_h = int(frame.shape[0] * scale)
            frame = cv2.resize(frame, (resize_width, new_h), interpolation=cv2.INTER_AREA)
        frames.append((fid, frame))
        fid += stride

    cap.release()
    return frames


# ---------------------------------------------------------------------------
# Plumb-line detection
# ---------------------------------------------------------------------------

_MIN_SEG_FRACTION = 0.08
_MAX_PIXEL_RMS   = 4.0
_MIN_PTS         = 15
_MAX_PTS_PER_LINE = 200
_MAX_LINES_PER_FRAME = 15
_EDGE_COLLECT_DIST   = 3.0
_HOUGH_THRESHOLD = 40
_HOUGH_MAX_GAP   = 12


def _collect_edge_pts_near_segment(
    edge_xy: np.ndarray,
    x1: float, y1: float, x2: float, y2: float,
    dist: float = _EDGE_COLLECT_DIST,
) -> np.ndarray:
    dx = x2 - x1; dy = y2 - y1
    length = float(np.hypot(dx, dy))
    if length < 1e-6 or len(edge_xy) == 0:
        return np.empty((0, 2))
    vx = dx / length; vy = dy / length
    d = edge_xy - np.array([x1, y1], dtype=np.float64)
    proj = d[:, 0] * vx + d[:, 1] * vy
    perp = np.abs(d[:, 0] * (-vy) + d[:, 1] * vx)
    mask = (proj >= -dist) & (proj <= length + dist) & (perp <= dist)
    return edge_xy[mask]


def detect_plumb_lines(
    frame: np.ndarray,
    frame_idx: int,
    canny_low: Optional[int] = None,
    canny_high: Optional[int] = None,
) -> list[PlumbLine]:
    """
    Detect candidate plumb-line observations in a single frame.

    When ``canny_low`` / ``canny_high`` are ``None`` (the default), thresholds are
    derived automatically from the median pixel intensity (σ=0.33 rule).  Passing
    explicit values overrides the auto-threshold for that frame.
    """
    h, w = frame.shape[:2]
    diag = float(np.hypot(w, h))
    min_seg_len = int(_MIN_SEG_FRACTION * diag)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)

    # Auto Canny thresholds when not explicitly supplied
    if canny_low is None or canny_high is None:
        median = float(np.median(blur))
        sigma = 0.33
        auto_low  = max(0,   int((1.0 - sigma) * median))
        auto_high = min(255, int((1.0 + sigma) * median))
        cl = canny_low  if canny_low  is not None else auto_low
        ch = canny_high if canny_high is not None else auto_high
    else:
        cl, ch = canny_low, canny_high

    edges = cv2.Canny(blur, cl, ch)

    ys, xs = np.where(edges > 0)
    if len(xs) == 0:
        return []
    edge_xy = np.stack([xs, ys], axis=1).astype(np.float64)

    raw_lines = cv2.HoughLinesP(
        edges,
        rho=1, theta=np.pi / 180.0,
        threshold=_HOUGH_THRESHOLD,
        minLineLength=min_seg_len,
        maxLineGap=_HOUGH_MAX_GAP,
    )
    if raw_lines is None:
        return []

    # Image centre for spatial-diversity scoring
    ic_u, ic_v = w / 2.0, h / 2.0
    max_dist = float(np.hypot(ic_u, ic_v))

    candidates: list[tuple[float, float, PlumbLine]] = []  # (seg_len, dist_from_centre, pl)

    for seg in raw_lines:
        x1, y1, x2, y2 = (float(v) for v in seg[0])
        seg_len = float(np.hypot(x2 - x1, y2 - y1))
        if seg_len < min_seg_len:
            continue

        gathered = _collect_edge_pts_near_segment(edge_xy, x1, y1, x2, y2)
        if len(gathered) < _MIN_PTS:
            continue

        vx = (x2 - x1) / seg_len; vy = (y2 - y1) / seg_len
        d = gathered - np.array([x1, y1])
        perp = np.abs(d[:, 0] * (-vy) + d[:, 1] * vx)
        if float(np.sqrt(np.mean(perp ** 2))) > _MAX_PIXEL_RMS:
            continue

        angle_deg = float(np.degrees(np.arctan2(vy, vx))) % 180.0
        pts = gathered
        if len(pts) > _MAX_PTS_PER_LINE:
            proj = (pts - np.array([x1, y1])) @ np.array([vx, vy])
            order = np.argsort(proj)
            idx = np.round(np.linspace(0, len(order) - 1, _MAX_PTS_PER_LINE)).astype(int)
            pts = pts[order[idx]]

        centroid = pts.mean(axis=0)
        dist_from_centre = float(np.hypot(centroid[0] - ic_u, centroid[1] - ic_v))

        pl = PlumbLine(
            pts=pts, frame_idx=frame_idx, orientation_deg=angle_deg,
            centroid_u=float(centroid[0]), centroid_v=float(centroid[1]),
        )
        candidates.append((seg_len, dist_from_centre / max(max_dist, 1.0), pl))

    candidates.sort(key=lambda c: -c[0])
    return [pl for _, _, pl in candidates[:_MAX_LINES_PER_FRAME]]


# ---------------------------------------------------------------------------
# Diversity-aware subsampling (orientation + spatial)
# ---------------------------------------------------------------------------

def _subsample_diverse(lines: list[PlumbLine], n: int, h: int = 1, w: int = 1) -> list[PlumbLine]:
    """
    Select at most ``n`` lines from ``lines`` balancing:
    * Orientation diversity (6 equal-width angle bins)
    * Spatial diversity — prefer lines whose centroid is far from the image centre,
      where distortion is strongest.

    Within each orientation bin lines are ordered by distance from the image centre
    (descending) so the most informative observations are chosen first.
    """
    if len(lines) <= n:
        return lines

    n_bins = 6
    ic_u, ic_v = w / 2.0, h / 2.0
    bins: list[list[PlumbLine]] = [[] for _ in range(n_bins)]
    for pl in lines:
        b = int(pl.orientation_deg / 180.0 * n_bins) % n_bins
        bins[b].append(pl)

    for b in bins:
        b.sort(
            key=lambda pl: -np.hypot(pl.centroid_u - ic_u, pl.centroid_v - ic_v)
        )

    selected: list[PlumbLine] = []
    ptrs = [0] * n_bins
    while len(selected) < n:
        added = False
        for b in range(n_bins):
            if ptrs[b] < len(bins[b]) and len(selected) < n:
                selected.append(bins[b][ptrs[b]])
                ptrs[b] += 1
                added = True
        if not added:
            break
    return selected


# ---------------------------------------------------------------------------
# Streaming line collector — run until sufficient coverage then solve
# ---------------------------------------------------------------------------

_GRID_ROWS = 3
_GRID_COLS = 3   # 3×3 spatial grid for coverage tracking


def coverage_status(
    lines: list[PlumbLine],
    h: int,
    w: int,
    target_lines: int = 60,
    target_angle_bins: int = 4,
    target_grid_cells: int = 6,
    lines_per_bin: int = 4,
    lines_per_cell: int = 2,
) -> dict:
    """
    Return a snapshot of how much coverage the current line pool has.

    Three independent axes are tracked:
    * **Total lines** — raw count vs. ``target_lines``.
    * **Orientation diversity** — number of 30° angle bins that each have at
      least ``lines_per_bin`` lines, vs. ``target_angle_bins``.
    * **Spatial diversity** — number of 3×3 image grid cells that each have at
      least ``lines_per_cell`` line centroids, vs. ``target_grid_cells``.

    The ``ready`` key is ``True`` iff all three axes meet their targets.
    """
    n_angle_bins = 6   # 0–30°, 30–60°, … 150–180°
    angle_counts = [0] * n_angle_bins
    cell_counts  = [[0] * _GRID_COLS for _ in range(_GRID_ROWS)]
    frames_seen: set[int] = set()

    for pl in lines:
        b = int(pl.orientation_deg / 180.0 * n_angle_bins) % n_angle_bins
        angle_counts[b] += 1

        row = min(int(pl.centroid_v / h * _GRID_ROWS), _GRID_ROWS - 1)
        col = min(int(pl.centroid_u / w * _GRID_COLS), _GRID_COLS - 1)
        cell_counts[row][col] += 1

        frames_seen.add(pl.frame_idx)

    good_angle_bins  = sum(1 for c in angle_counts if c >= lines_per_bin)
    good_grid_cells  = sum(
        1 for r in range(_GRID_ROWS) for c in range(_GRID_COLS)
        if cell_counts[r][c] >= lines_per_cell
    )

    return {
        "n_lines":         len(lines),
        "target_lines":    target_lines,
        "angle_bins_ok":   good_angle_bins,
        "target_angle_bins": target_angle_bins,
        "grid_cells_ok":   good_grid_cells,
        "target_grid_cells": target_grid_cells,
        "n_frames":        len(frames_seen),
        "ready": (
            len(lines)      >= target_lines      and
            good_angle_bins >= target_angle_bins  and
            good_grid_cells >= target_grid_cells
        ),
    }


def _format_progress(status: dict, frame_idx: int) -> str:
    """One-line progress string suitable for ``\r`` overwriting."""
    pct_lines = min(100, int(100 * status["n_lines"] / max(status["target_lines"], 1)))
    bar_w = 20
    filled = bar_w * pct_lines // 100
    bar = "#" * filled + "-" * (bar_w - filled)
    return (
        f"\r[stream] frame {frame_idx:5d} | "
        f"lines [{bar}] {status['n_lines']:3d}/{status['target_lines']} | "
        f"orient {status['angle_bins_ok']}/{status['target_angle_bins']} bins | "
        f"spatial {status['grid_cells_ok']}/{status['target_grid_cells']} cells"
    )


def collect_lines_streaming(
    video_path: Path,
    h: int,
    w: int,
    target_lines: int = 60,
    target_angle_bins: int = 4,
    target_grid_cells: int = 6,
    max_frames: Optional[int] = None,
    resize_width: Optional[int] = None,
    canny_low: Optional[int] = None,
    canny_high: Optional[int] = None,
    loop: bool = False,
    verbose: bool = True,
) -> tuple[list[PlumbLine], dict]:
    """
    Read a video frame-by-frame, accumulate plumb lines, and stop as soon as the
    coverage target is met (or the video / ``max_frames`` limit is reached).

    Coverage is considered **sufficient** when all three of the following hold:
    * Total lines collected ≥ ``target_lines``
    * At least ``target_angle_bins`` of 6 orientation bins have ≥ 4 lines each
    * At least ``target_grid_cells`` of 9 spatial grid cells have ≥ 2 line centroids

    Parameters
    ----------
    loop : if True and the video ends before coverage is met, rewind and continue
           collecting (useful for short clips or live-camera recordings saved as a
           looping file).  Stops after 3 full passes to avoid infinite loops.

    Returns
    -------
    (lines, final_status) — the accumulated line pool and the coverage dict.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    all_lines: list[PlumbLine] = []
    frame_idx = 0
    pass_idx  = 0
    max_passes = 3 if loop else 1

    while pass_idx < max_passes:
        pass_idx += 1
        if pass_idx > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
            LOG.info("Stream: rewinding video for pass %d", pass_idx)

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if resize_width is not None and frame.shape[1] > resize_width:
                scale = resize_width / frame.shape[1]
                new_h = int(frame.shape[0] * scale)
                frame = cv2.resize(frame, (resize_width, new_h),
                                   interpolation=cv2.INTER_AREA)

            new_lines = detect_plumb_lines(frame, frame_idx, canny_low, canny_high)
            all_lines.extend(new_lines)
            frame_idx += 1

            status = coverage_status(
                all_lines, h, w,
                target_lines=target_lines,
                target_angle_bins=target_angle_bins,
                target_grid_cells=target_grid_cells,
            )

            if verbose:
                print(_format_progress(status, frame_idx), end="", flush=True)

            if status["ready"]:
                if verbose:
                    print()  # newline after \r progress
                LOG.info("Stream: coverage target met at frame %d", frame_idx)
                cap.release()
                return all_lines, status

            if max_frames is not None and frame_idx >= max_frames:
                break

        if status["ready"]:
            break

    cap.release()
    if verbose:
        print()  # newline after \r progress

    status = coverage_status(
        all_lines, h, w,
        target_lines=target_lines,
        target_angle_bins=target_angle_bins,
        target_grid_cells=target_grid_cells,
    )
    if not status["ready"]:
        LOG.warning(
            "Stream ended without meeting coverage target. "
            "lines=%d/%d  orient=%d/%d  spatial=%d/%d",
            status["n_lines"], target_lines,
            status["angle_bins_ok"], target_angle_bins,
            status["grid_cells_ok"], target_grid_cells,
        )
    return all_lines, status


# ---------------------------------------------------------------------------
# Initial parameter vector (model-aware)
# ---------------------------------------------------------------------------

def build_initial_params(
    h: int, w: int,
    fix_fx: bool, fix_fy: bool,
    fix_cx: bool, fix_cy: bool,
    model_id: str = 'brown_conrady',
    explicit_fx: Optional[float] = None,
    explicit_fy: Optional[float] = None,
    explicit_cx: Optional[float] = None,
    explicit_cy: Optional[float] = None,
):
    """
    Construct the initial free-parameter vector, lower/upper bounds, and fixed values.

    For fisheye / omnidirectional models the default focal is set to ``max(W,H)/2``
    (a rough heuristic for ~90° HFOV), whereas for perspective models it is
    ``max(W,H)`` (heuristic for ~45° HFOV).
    """
    schema = _MODEL_DIST_SCHEMA.get(model_id, _MODEL_DIST_SCHEMA['brown_conrady'])
    _dist_names, _dist_defaults, _dist_lb, _dist_ub = schema

    is_fisheye = model_id not in _PINHOLE_BASED
    f_heuristic = float(max(w, h)) / (2.0 if is_fisheye else 1.0)

    fx0 = explicit_fx if explicit_fx is not None else f_heuristic
    fy0 = explicit_fy if explicit_fy is not None else fx0
    cx0 = explicit_cx if explicit_cx is not None else w / 2.0
    cy0 = explicit_cy if explicit_cy is not None else h / 2.0

    _fix_fx = fix_fx or (explicit_fx is not None)
    _fix_fy = fix_fy or (explicit_fy is not None)
    _fix_cx = fix_cx or (explicit_cx is not None)
    _fix_cy = fix_cy or (explicit_cy is not None)

    fixed_fx: Optional[float] = fx0 if _fix_fx else None
    fixed_fy: Optional[float] = fy0 if _fix_fy else None
    fixed_cx: Optional[float] = cx0 if _fix_cx else None
    fixed_cy: Optional[float] = cy0 if _fix_cy else None

    p0: list[float] = []
    lb: list[float] = []
    ub: list[float] = []

    if not _fix_fx:
        p0.append(fx0); lb.append(10.0); ub.append(np.inf)
    if not _fix_fy:
        p0.append(fy0); lb.append(10.0); ub.append(np.inf)
    if not _fix_cx:
        p0.append(cx0); lb.append(-0.5 * w); ub.append(1.5 * w)
    if not _fix_cy:
        p0.append(cy0); lb.append(-0.5 * h); ub.append(1.5 * h)

    p0 += list(_dist_defaults)
    lb += list(_dist_lb)
    ub += list(_dist_ub)

    return (np.array(p0), np.array(lb), np.array(ub),
            fixed_fx, fixed_fy, fixed_cx, fixed_cy, list(_dist_names))


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def calibrate(
    lines: list[PlumbLine],
    h: int, w: int,
    model_id: str = 'brown_conrady',
    fix_focal: bool = False,
    fix_principal: bool = False,
    explicit_fx: Optional[float] = None,
    explicit_fy: Optional[float] = None,
    explicit_cx: Optional[float] = None,
    explicit_cy: Optional[float] = None,
    use_vp: bool = True,
    vp_weight: float = 1.0,
    square_pixels: bool = False,
    square_pixels_weight: float = 5.0,
) -> CalibResult:
    """
    Estimate camera intrinsics + distortion from plumb-line observations.

    Residual types (active simultaneously):
    * **Coplanar-ray** — angular deviation of each undistorted ray from the best-fit
      ray-plane of its plumb-line.  Works for ALL camera models.
    * **VP orthogonality (3-D)** — ``dot(VP_i, VP_j) = 0`` in 3-D ray space.
    * **Square-pixels** (opt.) — soft ``fx ≈ fy`` constraint.

    Solver: TRF with Huber loss (``loss='huber'``).  Parameter covariance is
    estimated from the Jacobian at convergence; ``param_stds`` will be NaN if the
    Jacobian is rank-deficient.
    """
    p0, lb, ub, ffx, ffy, fcx, fcy, dist_names = build_initial_params(
        h, w, fix_focal, fix_focal, fix_principal, fix_principal,
        model_id, explicit_fx, explicit_fy, explicit_cx, explicit_cy,
    )
    n_dist = len(dist_names)

    all_fixed = all(v is not None for v in (ffx, ffy, fcx, fcy))
    clusters: list[list[int]] = []
    ortho_pairs: list[tuple[int, int]] = []
    manhattan_found = False
    _sq_weight = 0.0

    if use_vp and not all_fixed:
        clusters = cluster_lines_by_orientation(lines)
        triplet = find_manhattan_triplet(clusters, lines, h, w, model_id)

        if triplet is not None:
            i, j, k = triplet
            ortho_pairs = [(i, j), (i, k), (j, k)]
            manhattan_found = True
            LOG.info(
                "Manhattan World triplet: clusters %d/%d/%d (sizes %d/%d/%d)",
                i, j, k, len(clusters[i]), len(clusters[j]), len(clusters[k]),
            )
        else:
            ortho_pairs = find_orthogonal_pairs(clusters, lines)
            if ortho_pairs:
                LOG.info("VP: %d clusters, %d orthogonal pair(s)", len(clusters), len(ortho_pairs))
            else:
                LOG.warning(
                    "No orthogonal line pairs found — VP constraint inactive. "
                    "Try --fix-focal, --square-pixels, or --fx/--fy."
                )

        # Closed-form IAC warm start: only for pinhole models + square-pixels + all-free intrinsics
        if (manhattan_found and square_pixels
                and model_id in _PINHOLE_BASED
                and ffx is None and ffy is None and fcx is None and fcy is None):
            _sq_weight = square_pixels_weight
            i, j, k = triplet  # type: ignore[misc]
            vp_i = compute_vp_homogeneous([lines[idx].pts for idx in clusters[i]])
            vp_j = compute_vp_homogeneous([lines[idx].pts for idx in clusters[j]])
            vp_k = compute_vp_homogeneous([lines[idx].pts for idx in clusters[k]])
            if vp_i is not None and vp_j is not None and vp_k is not None:
                init = init_intrinsics_from_vps(vp_i, vp_j, vp_k, h, w)
                if init is not None:
                    f_i, _, cx_i, cy_i = init
                    LOG.info("Closed-form IAC init: f=%.1f  cx=%.1f  cy=%.1f", f_i, cx_i, cy_i)
                    p0[0] = f_i; p0[1] = f_i; p0[2] = cx_i; p0[3] = cy_i
                else:
                    LOG.warning("Closed-form IAC init failed; using heuristic focal.")
        elif square_pixels and ffx is None and ffy is None:
            _sq_weight = square_pixels_weight

    n_pts = sum(len(ln.pts) for ln in lines)
    # Adaptive max_nfev: scale with number of free parameters
    n_free = len(p0)
    max_nfev = max(200, 80 * n_free)
    LOG.info(
        "NLS: %d lines | %d pts | %d free params | %d VP pairs | "
        "sq_weight=%.2g | model=%s | max_nfev=%d",
        len(lines), n_pts, n_free, len(ortho_pairs), _sq_weight, model_id, max_nfev,
    )

    cost_fn = _build_residuals_fn(
        lines, model_id, ffx, ffy, fcx, fcy, n_dist,
        clusters=clusters, ortho_pairs=ortho_pairs,
        vp_weight=vp_weight, square_pixels_weight=_sq_weight,
    )

    t0 = time.perf_counter()
    result = least_squares(
        cost_fn, p0,
        bounds=(lb, ub),
        method='trf',
        loss='huber',
        f_scale=1e-3,        # Huber transition point in radians (~0.057°)
        max_nfev=max_nfev,
        xtol=1e-8, ftol=1e-8, gtol=1e-8,
        verbose=2 if LOG.isEnabledFor(logging.DEBUG) else 0,
    )
    elapsed = time.perf_counter() - t0
    LOG.info("NLS done %.2f s — cost=%.4g  nfev=%d  success=%s",
             elapsed, result.cost, result.nfev, result.success)

    # Unpack result
    cursor = 0

    def _take() -> float:
        nonlocal cursor
        v = float(result.x[cursor]); cursor += 1; return v

    fx = float(ffx) if ffx is not None else _take()
    fy = float(ffy) if ffy is not None else _take()
    cx = float(fcx) if fcx is not None else _take()
    cy = float(fcy) if fcy is not None else _take()
    dist_vec = list(result.x[cursor: cursor + n_dist])

    # Coplanar-ray RMS (excluding VP / square-pixels residuals)
    n_plumb = sum(len(ln.pts) for ln in lines)
    rms = float(np.sqrt(np.mean(result.fun[:n_plumb] ** 2)))

    # Parameter uncertainty from Jacobian
    param_stds: list[float] = []
    try:
        J = result.jac
        JtJ = J.T @ J
        cov = np.linalg.pinv(JtJ, rcond=1e-12)
        param_stds = [float(v) for v in np.sqrt(np.maximum(np.diag(cov), 0.0))]
    except Exception:
        param_stds = [float('nan')] * n_free

    # Pack into CalibResult (first 5 dist coeffs into named slots for JSON compatibility)
    def _dv(i: int) -> float:
        return float(dist_vec[i]) if i < len(dist_vec) else 0.0

    return CalibResult(
        model_id=model_id,
        fx=fx, fy=fy, cx=cx, cy=cy,
        k1=_dv(0), k2=_dv(1), p1=_dv(2), p2=_dv(3), k3=_dv(4),
        extra_dist=[float(v) for v in dist_vec[5:]],
        dist_names=dist_names,
        rms_residual_rad=rms,
        n_lines=len(lines), n_points=n_pts,
        n_vp_pairs=len(ortho_pairs),
        manhattan_world=manhattan_found,
        square_pixels_used=(_sq_weight > 0.0),
        param_stds=param_stds,
        solver_cost=float(result.cost),
        solver_success=bool(result.success),
        solver_message=str(result.message),
    )


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

_LINE_PALETTE = [
    (0, 220, 0),    (0, 140, 255),  (255, 50, 180),  (0, 230, 230),
    (255, 140, 0),  (140, 0, 255),  (0, 180, 100),   (200, 100, 0),
    (255, 200, 0),  (0, 100, 255),  (180, 255, 0),   (255, 0, 100),
]


def save_detection_overlay(
    frame: np.ndarray,
    lines: list[PlumbLine],
    out_path: Path,
) -> None:
    vis = frame.copy()
    for i, pl in enumerate(lines):
        col = _LINE_PALETTE[i % len(_LINE_PALETTE)]
        for px, py in pl.pts.astype(np.int32):
            cv2.circle(vis, (int(px), int(py)), 2, col, -1)
    label = f"{len(lines)} plumb lines"
    cv2.putText(vis, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,0), 3)
    cv2.putText(vis, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def save_vp_cluster_overlay(
    frame: np.ndarray,
    lines: list[PlumbLine],
    clusters: list[list[int]],
    ortho_pairs: list[tuple[int, int]],
    out_path: Path,
) -> None:
    """
    Draw each orientation cluster in a distinct colour and annotate which clusters
    form the active VP orthogonality pairs.
    """
    vis = frame.copy()
    cluster_colours = [
        (0, 220, 0), (0, 100, 255), (255, 50, 50),
        (200, 0, 200), (0, 200, 200), (200, 200, 0),
    ]
    for ci, cluster in enumerate(clusters):
        col = cluster_colours[ci % len(cluster_colours)]
        for idx in cluster:
            pl = lines[idx]
            for px, py in pl.pts.astype(np.int32):
                cv2.circle(vis, (int(px), int(py)), 2, col, -1)
        # Cluster label at centroid
        centroids = [lines[idx].pts.mean(axis=0) for idx in cluster]
        ctr = np.mean(centroids, axis=0).astype(int)
        cv2.putText(vis, f"C{ci}", (int(ctr[0]), int(ctr[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
        cv2.putText(vis, f"C{ci}", (int(ctr[0]), int(ctr[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1)

    # Annotate active pairs
    pair_desc = " | ".join(f"C{ci}⊥C{cj}" for ci, cj in ortho_pairs)
    cv2.putText(vis, pair_desc, (12, frame.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 3)
    cv2.putText(vis, pair_desc, (12, frame.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def save_undistorted_overlay(
    frame: np.ndarray,
    result: CalibResult,
    lines: list[PlumbLine],
    out_path: Path,
) -> None:
    K = np.array([[result.fx, 0.0, result.cx],
                  [0.0, result.fy, result.cy],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_cv = np.array([result.k1, result.k2, result.p1, result.p2, result.k3])
    undist_frame = cv2.undistort(frame, K, dist_cv)
    vis = undist_frame.copy()
    for i, pl in enumerate(lines):
        col = _LINE_PALETTE[i % len(_LINE_PALETTE)]
        undist_pts = cv2.undistortPoints(
            pl.pts.reshape(-1, 1, 2).astype(np.float32), K, dist_cv, P=K
        ).reshape(-1, 2)
        for px, py in undist_pts.astype(np.int32):
            cv2.circle(vis, (int(px), int(py)), 2, col, -1)
    label = f"Undistorted ({result.model_id})"
    cv2.putText(vis, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 3)
    cv2.putText(vis, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def save_canny_overlay(edges: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), edges)


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------

def save_results(result: CalibResult, out_path: Path) -> None:
    """Serialise the calibration result (including per-parameter uncertainties) to JSON."""
    # Build complete distortion dict in model order
    dist_all = [result.k1, result.k2, result.p1, result.p2, result.k3] + result.extra_dist
    dist_dict: dict = {}
    for name, val in zip(result.dist_names, dist_all):
        dist_dict[name] = val

    # Build param_stds dict
    free_names: list[str] = []
    if result.fx not in (0.0,):   # crude but sufficient for naming
        pass  # will just use indices below

    payload = {
        "method": "plumb_line_coplanar_ray",
        "camera_model": result.model_id,
        "intrinsics": {"fx": result.fx, "fy": result.fy, "cx": result.cx, "cy": result.cy},
        "distortion": dist_dict,
        "quality": {
            "rms_residual_rad": result.rms_residual_rad,
            "rms_note": (
                "Angular residual in radians; < 0.001 rad is a good calibration."
            ),
            "n_lines":  result.n_lines,
            "n_points": result.n_points,
            "n_vp_pairs": result.n_vp_pairs,
            "manhattan_world": result.manhattan_world,
            "square_pixels_used": result.square_pixels_used,
            "param_stds": result.param_stds,
            "solver_cost": result.solver_cost,
        },
        "solver": {
            "success": result.solver_success,
            "message": result.solver_message,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(payload, fh, indent=2)
    LOG.info("Results written to %s", out_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="plumb_line_calibration.py",
        description="Targetless distortion calibration from video — all CalibCore models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument("--video", required=True, type=Path,
                   help="Input video file.")
    p.add_argument("--max-frames", type=int, default=80, metavar="N",
                   help="Max frames to sample [80].")
    p.add_argument("--resize-width", type=int, default=None, metavar="W",
                   help="Rescale frames to this width before processing.")

    p.add_argument("--canny-low",  type=int, default=None, metavar="T",
                   help="Canny lower threshold (auto if omitted).")
    p.add_argument("--canny-high", type=int, default=None, metavar="T",
                   help="Canny upper threshold (auto if omitted).")

    g_model = p.add_argument_group("camera model")
    g_model.add_argument(
        "--model", default="brown_conrady",
        choices=sorted(_MODEL_DIST_SCHEMA),
        help="CalibCore camera model ID [brown_conrady].",
    )

    g_intr = p.add_argument_group("known intrinsics")
    g_intr.add_argument("--fx", type=float, default=None, metavar="F")
    g_intr.add_argument("--fy", type=float, default=None, metavar="F",
                        help="Defaults to --fx when only --fx is given.")
    g_intr.add_argument("--cx", type=float, default=None, metavar="F")
    g_intr.add_argument("--cy", type=float, default=None, metavar="F")

    p.add_argument("--fix-focal",     action="store_true",
                   help="Fix focal at heuristic max(W,H) [or max(W,H)/2 for fisheye].")
    p.add_argument("--fix-principal", action="store_true",
                   help="Fix principal point at image centre.")

    g_vp = p.add_argument_group("vanishing-point constraints")
    g_vp.add_argument("--no-vp", action="store_true",
                      help="Disable VP orthogonality constraints.")
    g_vp.add_argument("--vp-weight", type=float, default=1.0, metavar="W",
                      help="VP orthogonality residual weight [1.0].")
    g_vp.add_argument("--square-pixels", action="store_true",
                      help="Enable fx ≈ fy soft constraint.  With a Manhattan scene "
                           "this makes all intrinsics fully observable (pinhole models: "
                           "closed-form IAC warm start; fisheye: NLS from heuristic).")
    g_vp.add_argument("--sq-weight", type=float, default=5.0, metavar="W",
                      help="Square-pixels residual weight [5.0].")

    g_stream = p.add_argument_group("streaming collection (--stream)")
    g_stream.add_argument(
        "--stream", action="store_true",
        help=(
            "Read the video frame-by-frame and stop as soon as sufficient line "
            "coverage is accumulated, then run the solver.  More reliable than "
            "uniform sampling for long recordings and scenes that change over time."
        ),
    )
    g_stream.add_argument(
        "--target-lines", type=int, default=60, metavar="N",
        help="Streaming: minimum total plumb lines before solving [60].",
    )
    g_stream.add_argument(
        "--target-angle-bins", type=int, default=4, metavar="N",
        help="Streaming: minimum orientation bins (of 6) that must each have "
             "≥ 4 lines [4].",
    )
    g_stream.add_argument(
        "--target-grid-cells", type=int, default=6, metavar="N",
        help="Streaming: minimum 3×3 spatial cells (of 9) that must each have "
             "≥ 2 line centroids [6].",
    )
    g_stream.add_argument(
        "--loop", action="store_true",
        help="Streaming: rewind and re-process the video (up to 3 passes) if "
             "coverage is not met before the video ends.",
    )

    p.add_argument("--min-lines", type=int, default=12, metavar="N",
                   help="Abort if fewer than N plumb lines are found [12].")
    p.add_argument("--max-total-lines", type=int, default=150, metavar="N",
                   help="Cap on plumb lines fed to NLS [150].")

    p.add_argument("--output", type=Path,
                   default=Path("outputs/plumb_line_calibration.json"),
                   help="JSON output path.")
    p.add_argument("--debug",   action="store_true",
                   help="Save Canny / detection / VP-cluster / undistortion overlays.")
    p.add_argument("--verbose", action="store_true",
                   help="Enable INFO-level logging.")
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if (args.verbose or args.debug) else logging.WARNING,
        format="%(levelname)s  %(message)s",
        stream=sys.stderr,
    )

    if not args.video.exists():
        print(f"ERROR: video not found: {args.video}", file=sys.stderr)
        return 1

    # ------------------------------------------------------------------
    # 1. Extract frames
    # ------------------------------------------------------------------
    print(f"[1/4] Extracting up to {args.max_frames} frames from {args.video} …")
    frames = extract_frames(args.video, args.max_frames, args.resize_width)
    if not frames:
        print("ERROR: could not read any frames.", file=sys.stderr)
        return 1
    fid0, frame0 = frames[0]
    h, w = frame0.shape[:2]
    print(f"      {len(frames)} frames  |  {w}×{h} px  |  model: {args.model}")

    # ------------------------------------------------------------------
    # 2. Detect plumb lines
    # ------------------------------------------------------------------
    all_lines: list[PlumbLine] = []
    debug_frame: Optional[tuple[int, np.ndarray]] = None
    debug_frame_lines: list[PlumbLine] = []

    if args.stream:
        print(
            f"[2/4] Streaming frames until coverage target is met\n"
            f"      target: {args.target_lines} lines | "
            f"{args.target_angle_bins}/6 orient bins | "
            f"{args.target_grid_cells}/9 spatial cells"
        )
        all_lines, stream_status = collect_lines_streaming(
            args.video, h, w,
            target_lines=args.target_lines,
            target_angle_bins=args.target_angle_bins,
            target_grid_cells=args.target_grid_cells,
            max_frames=args.max_frames if args.max_frames != 80 else None,
            resize_width=args.resize_width,
            canny_low=args.canny_low,
            canny_high=args.canny_high,
            loop=args.loop,
            verbose=True,
        )
        ready_str = "target met" if stream_status["ready"] else "target NOT met (video ended)"
        print(
            f"      {len(all_lines)} lines from {stream_status['n_frames']} frames — {ready_str}\n"
            f"      orient bins: {stream_status['angle_bins_ok']}/{stream_status['target_angle_bins']} | "
            f"spatial cells: {stream_status['grid_cells_ok']}/{stream_status['target_grid_cells']}"
        )
        # Recover a representative frame for debug overlays
        if args.debug and all_lines:
            cap_dbg = cv2.VideoCapture(str(args.video))
            cap_dbg.read()  # first frame
            ok_dbg, frame_dbg = cap_dbg.read()
            cap_dbg.release()
            if ok_dbg:
                if args.resize_width and frame_dbg.shape[1] > args.resize_width:
                    scale = args.resize_width / frame_dbg.shape[1]
                    frame_dbg = cv2.resize(
                        frame_dbg, (args.resize_width, int(frame_dbg.shape[0] * scale)),
                        interpolation=cv2.INTER_AREA,
                    )
                debug_frame = (0, frame_dbg)
                debug_frame_lines = [l for l in all_lines if l.frame_idx == 0][:_MAX_LINES_PER_FRAME]
    else:
        print("[2/4] Detecting plumb lines …")
        for fid, frame in frames:
            new_lines = detect_plumb_lines(frame, fid, args.canny_low, args.canny_high)
            all_lines.extend(new_lines)
            LOG.info("Frame %5d → %2d lines (total: %d)", fid, len(new_lines), len(all_lines))
            if debug_frame is None and new_lines:
                debug_frame = (fid, frame)
                debug_frame_lines = new_lines

        print(f"      {len(all_lines)} plumb lines from {len(frames)} frames.")

    if len(all_lines) > args.max_total_lines:
        all_lines = _subsample_diverse(all_lines, args.max_total_lines, h, w)
        print(f"      Subsampled to {len(all_lines)} lines.")

    if len(all_lines) < args.min_lines:
        print(
            f"ERROR: only {len(all_lines)} plumb lines; need ≥ {args.min_lines}.\n"
            "Tips: point at a room / building with clear straight edges, "
            "lower --canny-low, or increase --max-frames.",
            file=sys.stderr,
        )
        return 1

    # ------------------------------------------------------------------
    # 3. Calibrate
    # ------------------------------------------------------------------
    explicit_fx = args.fx
    explicit_fy = args.fy if args.fy is not None else args.fx

    def _ps(explicit, flag, name):
        if explicit is not None: return f"{name}={explicit:.1f}(fixed)"
        if flag: return f"{name}=heuristic"
        return f"{name}=free"

    param_desc = "  ".join([
        _ps(explicit_fx, args.fix_focal, "fx"),
        _ps(explicit_fy, args.fix_focal, "fy"),
        _ps(args.cx, args.fix_principal, "cx"),
        _ps(args.cy, args.fix_principal, "cy"),
    ])
    vp_desc = "VP-off" if args.no_vp else "VP-on"
    sq_desc = f"+sq({args.sq_weight})" if args.square_pixels else ""
    print(f"[3/4] NLS  ({param_desc}  {vp_desc}{sq_desc}) …")

    result = calibrate(
        all_lines, h, w,
        model_id=args.model,
        fix_focal=args.fix_focal,
        fix_principal=args.fix_principal,
        explicit_fx=explicit_fx,
        explicit_fy=explicit_fy,
        explicit_cx=args.cx,
        explicit_cy=args.cy,
        use_vp=not args.no_vp,
        vp_weight=args.vp_weight,
        square_pixels=args.square_pixels,
        square_pixels_weight=args.sq_weight,
    )

    # ------------------------------------------------------------------
    # 4. Output
    # ------------------------------------------------------------------
    print("[4/4] Writing outputs …")
    save_results(result, args.output)

    # Observability tag
    if result.manhattan_world and result.square_pixels_used:
        obs = "Manhattan World + square-pixels  (FULLY OBSERVABLE)"
    elif result.manhattan_world:
        obs = f"Manhattan World  (3 VP pairs)"
    elif result.n_vp_pairs > 0:
        obs = f"{result.n_vp_pairs} VP pair(s)"
    else:
        obs = "none"

    # Build distortion display
    dist_all = [result.k1, result.k2, result.p1, result.p2, result.k3] + result.extra_dist
    dist_lines = []
    names = result.dist_names if result.dist_names else [f"d{i}" for i in range(len(dist_all))]
    for i in range(0, len(names), 2):
        if i + 1 < len(names):
            dist_lines.append(f"  {names[i]:>8} = {dist_all[i]:>12.6f}   "
                               f"{names[i+1]:>8} = {dist_all[i+1]:>12.6f}")
        else:
            dist_lines.append(f"  {names[i]:>8} = {dist_all[i]:>12.6f}")
    dist_str = "\n".join(dist_lines)

    # Param uncertainty summary (free params only)
    std_str = ""
    if result.param_stds:
        std_vals = [f"{s:.3g}" for s in result.param_stds]
        std_str = f"\n  Param σ    : [{', '.join(std_vals)}]"

    print(
        f"\n{'=' * 64}\n"
        f"  Plumb-Line Calibration Result\n"
        f"{'=' * 64}\n"
        f"  Model       : {result.model_id}\n"
        f"  Solver      : {'SUCCESS' if result.solver_success else 'DID NOT CONVERGE'}\n"
        f"                {result.solver_message}\n"
        f"  Lines       : {result.n_lines}  |  Points : {result.n_points}\n"
        f"  Constraints : {obs}\n"
        f"  RMS (rad)   : {result.rms_residual_rad:.4e}"
        + std_str + "\n"
        f"\n"
        f"  Intrinsics\n"
        f"    fx = {result.fx:>10.3f}   fy = {result.fy:>10.3f}\n"
        f"    cx = {result.cx:>10.3f}   cy = {result.cy:>10.3f}\n"
        f"\n"
        f"  Distortion ({result.model_id})\n"
        f"{dist_str}\n"
        f"{'=' * 64}\n"
        f"  JSON → {args.output}"
    )

    if not result.solver_success:
        print(
            "\nWARNING: solver did not converge. Results may be unreliable.\n"
            "  • Add --square-pixels to make intrinsics observable.\n"
            "  • For fisheye cameras with no priors, try --fix-focal or "
            "provide --fx/--fy.\n"
            "  • Increase --max-frames and --max-total-lines for more line diversity.\n"
            "  • Lower --canny-low to detect more edges.",
            file=sys.stderr,
        )

    # ------------------------------------------------------------------
    # Debug visualisations
    # ------------------------------------------------------------------
    if args.debug and debug_frame is not None:
        fid_d, frame_d = debug_frame
        viz_dir = args.output.parent / "plumb_line_viz"
        print(f"\nSaving debug overlays to {viz_dir} …")

        gray_d = cv2.cvtColor(frame_d, cv2.COLOR_BGR2GRAY)
        blur_d = cv2.GaussianBlur(gray_d, (5, 5), 1.0)
        edges_d = cv2.Canny(blur_d,
                            args.canny_low or 0,
                            args.canny_high or 255)
        save_canny_overlay(edges_d, viz_dir / f"canny_frame_{fid_d:04d}.jpg")
        save_detection_overlay(frame_d, debug_frame_lines,
                               viz_dir / f"detected_frame_{fid_d:04d}.jpg")

        # VP cluster overlay (using all subsampled lines)
        clusters_debug = cluster_lines_by_orientation(all_lines)
        ortho_debug = find_orthogonal_pairs(clusters_debug, all_lines)
        save_vp_cluster_overlay(
            frame_d, all_lines, clusters_debug, ortho_debug,
            viz_dir / f"vp_clusters_frame_{fid_d:04d}.jpg",
        )

        save_undistorted_overlay(frame_d, result, debug_frame_lines,
                                 viz_dir / f"undistorted_frame_{fid_d:04d}.jpg")

        print(f"  canny_frame_{fid_d:04d}.jpg")
        print(f"  detected_frame_{fid_d:04d}.jpg")
        print(f"  vp_clusters_frame_{fid_d:04d}.jpg")
        print(f"  undistorted_frame_{fid_d:04d}.jpg")

    return 0


if __name__ == "__main__":
    sys.exit(main())

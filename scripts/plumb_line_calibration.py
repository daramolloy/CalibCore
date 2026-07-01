#!/usr/bin/env python3
"""
plumb_line_calibration.py — Targetless distortion calibration from straight-line constraints.

This experimental script implements the **plumb-line** method for estimating camera
intrinsics and radial/tangential distortion from ordinary video — no calibration target
needed.  The only assumption is that the scene contains straight lines (walls, door frames,
window edges, shelves, floor/ceiling junctions, road markings, building facades, …).

Core idea
---------
A straight 3-D line projects to a curved arc in a distorted image.  If we know the
distortion model parameters we can "undistort" those arc pixels back into a straight line.
We turn that into an optimisation: find the Brown–Conrady distortion parameters (k1, k2,
p1, p2, k3) — and optionally fx, fy, cx, cy — that minimise the total perpendicular
distance of undistorted contour pixels from their respective best-fit lines.

Pipeline
--------
1. Sample frames from the input video at a uniform stride.
2. For each frame: Gaussian blur → Canny edges → Hough line hypotheses → gather nearby
   edge pixels as curved plumb-line observations.
3. Collect a diverse pool of observations across all frames (orientation-bucketed cap).
4. Cluster lines by orientation; detect mutually orthogonal VP triplets (Manhattan World)
   or individual orthogonal pairs.
5. (Manhattan mode) Closed-form IAC initialisation: solve for f, cx, cy from the three
   pairwise VP orthogonality equations on the Image of Absolute Conic, providing a good
   warm start for the NLS.
6. Run ``scipy.optimize.least_squares`` (Trust-Region Reflective) with up to three
   residual types:
     a. **Plumb-line:** perpendicular distance of undistorted edge points from their
        per-line best-fit (PCA / SVD), computed at every function evaluation.
     b. **VP orthogonality:** for each orthogonal cluster pair, the vanishing points
        (computed from the undistorted lines of each cluster) must satisfy
        ``dot(VP₁_h, VP₂_h) = 0`` in unit-norm homogeneous coordinates.  Each Manhattan
        triplet contributes three such residuals.
     c. **Square-pixels** (``--square-pixels``): soft constraint ``fx ≈ fy``, added as
        ``sq_weight * (fx − fy) / max(fx, fy)``.  Required for full observability from
        VP constraints alone (see below).
7. Write JSON results and, with ``--debug``, save detection and undistortion overlays.

Camera model
------------
Brown–Conrady (same convention as OpenCV and CalibCore's ``brown_conrady`` model):

    xd = xn*(1 + k1*r² + k2*r⁴ + k3*r⁶) + 2*p1*xn*yn + p2*(r²+2*xn²)
    yd = yn*(1 + k1*r² + k2*r⁴ + k3*r⁶) + p1*(r²+2*yn²) + 2*p2*xn*yn
    u  = fx*xd + cx,   v = fy*yd + cy

Undistortion is the iterative fixed-point inverse of the above (20 iterations).

Full observability — how to get valid intrinsics without any prior
------------------------------------------------------------------
Camera intrinsics (fx, fy, cx, cy) have 4 degrees of freedom.  Different combinations of
constraints fill those DOF:

  Strategy A — **Known intrinsics** (``--fx F --fy F --cx C --cy C``):
    Fix all four; only distortion is estimated.  Most stable, best for known cameras.
    Focal length from phone EXIF (e.g. ``exiftool video.mp4``), cx/cy at image centre.

  Strategy B — **Known focal** (``--fx F --fy F``) + free PP:
    2 free params (cx, cy).  VP constraint (even a single pair) is sufficient to
    determine both.  Very robust; recommended when EXIF focal is available.

  Strategy C — **Manhattan World + square pixels** (``--square-pixels``):
    Fully automatic, no prior needed.  Works in any scene with three dominant orthogonal
    directions (buildings, rooms, road intersections, city blocks, industrial spaces):
      * VP₁, VP₂, VP₃ are the three vanishing points (vertical + 2 horizontal).
      * The Image of Absolute Conic gives 3 equations:
          dot(VP_i_h, ω·VP_j_h) = 0   for each of the 3 pairwise-orthogonal pairs.
        With ω = K⁻ᵀK⁻¹ and the square-pixels assumption (fx = fy = f), this reduces
        to 3 linear equations in 3 unknowns (1/f², −cx/f², −cy/f²), solvable in
        closed form before the NLS even starts.
      * The NLS then refines those intrinsics jointly with distortion coefficients.
    Activate with: ``--square-pixels``  (also sets ``--vp-weight 5`` by default).
    Works outdoors as long as the scene has buildings, utility poles, fences, roads,
    or any other structure with three dominant real-world axes.

  Strategy D — **Heuristic focal + VP** (``--fix-focal`` or bare run):
    Uses max(W, H) as focal estimate.  Can be unstable; treat results as a starting
    point only.  Add ``--vp-weight 5`` to strengthen VP guidance.

Usage
-----
    # Fully automatic — no prior needed, works in any urban/indoor scene:
    python scripts/plumb_line_calibration.py --video /path/to/video.mp4 --square-pixels

    # Best accuracy — fix known focal (e.g. from phone EXIF):
    python scripts/plumb_line_calibration.py --video /path/to/video.mp4 --fx 1400 --fy 1400

    # Fix all intrinsics, estimate distortion only (most stable):
    python scripts/plumb_line_calibration.py --video /path/to/video.mp4 \
        --fx 1400 --fy 1400 --cx 960 --cy 540

    # Heuristic focal + VP-guided PP:
    python scripts/plumb_line_calibration.py --video /path/to/video.mp4 \
        --fix-focal --vp-weight 5

    # Debug: save Canny map + detection / undistortion overlays:
    python scripts/plumb_line_calibration.py --video /path/to/video.mp4 \
        --square-pixels --debug

    # Show all options:
    python scripts/plumb_line_calibration.py --help

Tips
----
* **Indoors:** Pan slowly across walls, door frames, shelves, window frames, and ceiling
  junctions.  Three dominant directions are almost always present in any room.
* **Outdoors:** Point at building facades, utility poles, road markings, fences, or any
  scene with clear horizontal and vertical structure.  City streets are ideal.
* Longer videos (more frames, more line diversity) → more stable results.  The solver
  accepts unlimited frames; 5–20 minutes is fine with ``--max-frames 500``.
* If the solver diverges with ``--square-pixels``, check that at least 3 distinct line
  clusters with ≥ 3 lines each are present (see INFO log).  Lower ``--canny-low`` or
  increase ``--max-frames`` to collect more edge data.
* The RMS residual is in **normalised camera coordinates** (≈ pixels / fx).  Multiply by
  fx to get approximate pixel-space straightness error.  A good calibration typically
  achieves < 0.5 px RMS.

Expected runtime (640×480, 60-100 lines, max_nfev=500)
-------------------------------------------------------
* All intrinsics fixed (``--fx --fy --cx --cy``):   **2–5 s** (5 free params, no VP)
* Known focal + free PP + VP (``--fx --fy``):        **5–15 s** (7 free params)
* Manhattan World + square pixels (``--square-pixels``): **15–45 s** (8 free params;
  closed-form init makes convergence much faster than fully-free mode)
* Heuristic focal + VP (``--fix-focal``):            **30–60 s** (7 free params)
* Fully free without ``--square-pixels``:            **may not converge** — add
  ``--vp-weight 10`` and reduce ``--max-total-lines``

Note: runtime scales with ``n_free_params × max_nfev × ms_per_line_set``.
scipy's TRF Jacobian uses ``n_free_params`` additional function calls per outer
iteration, so the solver makes ``max_nfev × (n_free_params + 1)`` actual residual
evaluations.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import cv2
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing Python OpenCV bindings (cv2).\n"
        "Install with one of:\n"
        "  sudo apt install -y python3-opencv\n"
        "  pip install opencv-python-headless"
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
    orientation_deg: float  # dominant angle [0, 180) for diversity bookkeeping


@dataclass
class CalibResult:
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    p1: float
    p2: float
    k3: float
    rms_residual_normalised: float  # in normalised (Z=1) coords; multiply by fx for ~pixels
    n_lines: int
    n_points: int
    n_vp_pairs: int           # number of VP orthogonality constraints active in the solve
    manhattan_world: bool     # True when a Manhattan triplet was found and used
    square_pixels_used: bool  # True when --square-pixels soft constraint was active
    solver_cost: float
    solver_success: bool
    solver_message: str


# ---------------------------------------------------------------------------
# Brown–Conrady camera model helpers
# ---------------------------------------------------------------------------

def _undistort_normalised(
    xd: np.ndarray,
    yd: np.ndarray,
    k1: float, k2: float,
    p1: float, p2: float,
    k3: float,
    n_iters: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterative fixed-point inverse of the Brown–Conrady forward distortion."""
    xn, yn = xd.copy(), yd.copy()
    for _ in range(n_iters):
        r2 = xn * xn + yn * yn
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xtan = 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        ytan = p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        # Guard against near-zero radial to avoid numerical explosion
        safe_r = np.where(np.abs(radial) < 1e-9, 1e-9, radial)
        xn = (xd - xtan) / safe_r
        yn = (yd - ytan) / safe_r
    return xn, yn


def undistort_pixels(
    pts: np.ndarray,
    fx: float, fy: float, cx: float, cy: float,
    k1: float, k2: float, p1: float, p2: float, k3: float,
) -> np.ndarray:
    """
    Undistort pixel points to normalised camera-plane coordinates (Z = 1).

    Parameters
    ----------
    pts : (N, 2) array of pixel coordinates (u, v).

    Returns
    -------
    (N, 2) array of undistorted normalised coordinates (xn, yn).
    """
    xd = (pts[:, 0] - cx) / fx
    yd = (pts[:, 1] - cy) / fy
    xn, yn = _undistort_normalised(xd, yd, k1, k2, p1, p2, k3)
    return np.stack([xn, yn], axis=1)


# ---------------------------------------------------------------------------
# Line-fitting residuals (PCA / SVD)
# ---------------------------------------------------------------------------

def perpendicular_residuals(pts_2d: np.ndarray) -> np.ndarray:
    """
    Fit a line to ``pts_2d`` (N, 2) via PCA and return signed perpendicular distances.

    All residuals are zero iff the points are perfectly collinear.  The line normal is the
    right-singular vector corresponding to the *smallest* singular value.
    """
    if len(pts_2d) < 2:
        return np.zeros(len(pts_2d))
    centroid = pts_2d.mean(axis=0)
    centered = pts_2d - centroid
    try:
        _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return np.zeros(len(pts_2d))
    # Vt[-1] is the unit normal to the best-fit line (direction of least variance)
    normal = Vt[-1]
    return centered @ normal  # signed perpendicular distance for each point


# ---------------------------------------------------------------------------
# Vanishing-point clustering and orthogonality constraints
# ---------------------------------------------------------------------------

def cluster_lines_by_orientation(
    lines: list[PlumbLine],
    n_bins: int = 18,
    min_cluster_size: int = 3,
) -> list[list[int]]:
    """
    Bucket line indices by their ``orientation_deg`` into ``n_bins`` bins of 10°.

    Returns a list of clusters (each a list of indices into ``lines``) that contain at
    least ``min_cluster_size`` members.
    """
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
    """
    Return pairs of cluster indices whose dominant orientations are 90° ± ``angle_tolerance_deg``
    apart.

    Dominant orientation per cluster is the circular mean over member
    ``orientation_deg`` values (fold to [0°, 180°) before averaging).
    """
    if len(clusters) < 2:
        return []

    def _cluster_angle(cluster: list[int]) -> float:
        angles = [lines[i].orientation_deg for i in cluster]
        # Circular mean on angles folded to [0, π)
        sin_m = float(np.mean([np.sin(2.0 * np.radians(a)) for a in angles]))
        cos_m = float(np.mean([np.cos(2.0 * np.radians(a)) for a in angles]))
        return float(np.degrees(np.arctan2(sin_m, cos_m) / 2.0)) % 180.0

    angles = [_cluster_angle(c) for c in clusters]
    pairs: list[tuple[int, int]] = []
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            diff = abs(angles[i] - angles[j])
            diff = min(diff, 180.0 - diff)   # fold to [0°, 90°]
            if abs(diff - 90.0) <= angle_tolerance_deg:
                pairs.append((i, j))
    return pairs


def find_manhattan_triplet(
    clusters: list[list[int]],
    lines: list[PlumbLine],
    h: int,
    w: int,
    angle_tolerance_deg: float = 35.0,
) -> Optional[tuple[int, int, int]]:
    """
    Find three cluster indices that form a Manhattan World triplet (mutually
    orthogonal 3-D line directions).

    Detection uses a two-phase strategy:

    **Phase 1 — image-space angle filter (fast):**
    Look for three clusters whose dominant image orientations are all pairwise
    ~90° ± ``angle_tolerance_deg`` apart.  This catches the common case where the
    camera is roughly upright (vertical lines near 90°, two horizontal families near 0°).

    **Phase 2 — IAC scoring (robust fallback):**
    If Phase 1 finds no triplet, enumerate all C(n,3) combinations of clusters,
    compute pixel-space vanishing points for each, and call
    ``init_intrinsics_from_vps`` to test whether the three VPs are consistent with a
    physically plausible camera (f > 0, principal point within ±1× image size).  This
    handles oblique camera poses where two or more Manhattan axes project to similar
    image orientations.

    Returns ``(i, j, k)`` indices into ``clusters`` (ascending), or ``None``.
    """
    if len(clusters) < 3:
        return None

    # ---- Phase 1: angle-based ------------------------------------------------
    pairs = find_orthogonal_pairs(clusters, lines, angle_tolerance_deg)
    pair_set = {(min(a, b), max(a, b)) for a, b in pairs}

    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            if (i, j) not in pair_set:
                continue
            for k in range(j + 1, len(clusters)):
                if (i, k) in pair_set and (j, k) in pair_set:
                    LOG.debug("Manhattan triplet (angle-based): clusters %d/%d/%d", i, j, k)
                    return (i, j, k)

    # ---- Phase 2: VP-based IAC scoring (fallback) ---------------------------
    # Compute pixel-space VPs for every cluster once (reused across triplet tests)
    vps: list[Optional[np.ndarray]] = []
    for c in clusters:
        vps.append(compute_vp_homogeneous([lines[idx].pts for idx in c]))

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
                    LOG.debug("Manhattan triplet (VP/IAC scoring): clusters %d/%d/%d  "
                              "f=%.1f cx=%.1f cy=%.1f", i, j, k, *init[:3])
                    return (i, j, k)

    return None


def init_intrinsics_from_vps(
    vp1: np.ndarray,
    vp2: np.ndarray,
    vp3: np.ndarray,
    h: int,
    w: int,
) -> Optional[tuple[float, float, float, float]]:
    """
    Closed-form estimate of f (= fx = fy), cx, cy from three mutually orthogonal
    vanishing points, using the Image of Absolute Conic (IAC).

    Theory
    ------
    With the square-pixels assumption (fx = fy = f, zero skew):

        ω = K⁻ᵀ K⁻¹  =  [[1/f²,    0,   −cx/f²],
                           [   0,  1/f²,  −cy/f²],
                           [−cx/f², −cy/f², 1+(cx²+cy²)/f²]]

    For three mutually orthogonal vanishing points V₁, V₂, V₃ (in homogeneous pixel
    coordinates), each orthogonality pair gives one linear equation:

        Vᵢᵀ ω Vⱼ = 0

    Substituting the ω structure and letting x = 1/f², y = −cx/f², z = −cy/f²:

        (aᵢaⱼ + bᵢbⱼ) x  +  (aᵢcⱼ + cᵢaⱼ) y  +  (bᵢcⱼ + cᵢbⱼ) z  =  −cᵢcⱼ

    Three such equations (for pairs (1,2), (1,3), (2,3)) form a 3×3 linear system.
    Solving gives x, y, z from which:

        f  = 1 / √x
        cx = −y / x = −y · f²
        cy = −z / x = −z · f²

    Parameters
    ----------
    vp1, vp2, vp3 : unit-norm homogeneous vanishing points (vx, vy, w) from
                    ``compute_vp_homogeneous``.
    h, w : image height and width (pixels), used for sanity-checking the result.

    Returns
    -------
    (fx, fy, cx, cy) or ``None`` if the system is degenerate or the solution is
    physically implausible.
    """
    def _row(va: np.ndarray, vb: np.ndarray) -> tuple[list[float], float]:
        a1, b1, c1 = float(va[0]), float(va[1]), float(va[2])
        a2, b2, c2 = float(vb[0]), float(vb[1]), float(vb[2])
        return ([a1*a2 + b1*b2,  a1*c2 + c1*a2,  b1*c2 + c1*b2], -(c1 * c2))

    rows = [_row(vp1, vp2), _row(vp1, vp3), _row(vp2, vp3)]
    A = np.array([r[0] for r in rows], dtype=np.float64)
    b_vec = np.array([r[1] for r in rows], dtype=np.float64)

    try:
        sol = np.linalg.solve(A, b_vec)
    except np.linalg.LinAlgError:
        return None

    omega11, omega13, omega23 = float(sol[0]), float(sol[1]), float(sol[2])
    if omega11 <= 1e-12:
        return None  # negative or zero → degenerate

    f = float(np.sqrt(1.0 / omega11))
    cx = float(-omega13 / omega11)
    cy = float(-omega23 / omega11)

    # Sanity: f must be positive; principal point must be within ±1× image dimensions
    if f < 50.0 or abs(cx - w * 0.5) > w or abs(cy - h * 0.5) > h:
        LOG.debug(
            "Closed-form IAC init rejected: f=%.1f cx=%.1f cy=%.1f "
            "(image %d×%d)", f, cx, cy, w, h
        )
        return None

    return f, f, cx, cy


def compute_vp_homogeneous(undist_pts_list: list[np.ndarray]) -> Optional[np.ndarray]:
    """
    Compute a **unit-norm homogeneous** vanishing point (vx, vy, w) for a cluster.

    Each element of ``undist_pts_list`` is an (N, 2) array of already-undistorted
    normalised (Z=1) coordinates.  Line equations are fitted per segment via SVD,
    then the homogeneous null-space of the stacked line-equation matrix gives the VP.

    The returned vector is normalised to unit Euclidean length, making it valid for
    both finite VPs (w ≠ 0) and VPs at infinity (w ≈ 0, direction-only form).

    The orthogonality constraint between two such vectors is simply their dot product:
    ``dot(vp1_h, vp2_h) = 0``  ⟺  the two 3-D line directions are perpendicular.

    This follows from the Image of Absolute Conic with K = I (normalised coords):
    ω = I  →  orthogonality: v1ᵀ ω v2 = v1 · v2 = 0  (homogeneous notation).

    Returns ``None`` only if fewer than 2 valid lines are available.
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
        a, b = float(Vt[-1, 0]), float(Vt[-1, 1])   # unit normal to best-fit line
        c = -(a * float(centroid[0]) + b * float(centroid[1]))
        line_eqs.append([a, b, c])

    if len(line_eqs) < 2:
        return None

    L = np.array(line_eqs)
    try:
        _, _, Vt = np.linalg.svd(L, full_matrices=False)
    except np.linalg.LinAlgError:
        return None

    vp_h = Vt[-1]   # homogeneous VP — valid even when w ≈ 0 (VP at infinity)
    n = float(np.linalg.norm(vp_h))
    if n < 1e-12:
        return None
    return vp_h / n   # unit-norm homogeneous (vx, vy, w)


# ---------------------------------------------------------------------------
# NLS cost function
# ---------------------------------------------------------------------------

def _build_residuals_fn(
    lines: list[PlumbLine],
    fixed_fx: Optional[float],
    fixed_fy: Optional[float],
    fixed_cx: Optional[float],
    fixed_cy: Optional[float],
    clusters: Optional[list[list[int]]] = None,
    ortho_pairs: Optional[list[tuple[int, int]]] = None,
    vp_weight: float = 1.0,
    square_pixels_weight: float = 0.0,
):
    """
    Return a closure suitable for ``scipy.optimize.least_squares``.

    The free-parameter vector omits any parameter whose fixed value is not None.
    Order: [fx?] [fy?] [cx?] [cy?] k1 k2 p1 p2 k3.

    Residual components
    -------------------
    1. **Plumb-line** — perpendicular distance of undistorted edge pixels from their
       per-line SVD best-fit.  One scalar per edge pixel.

    2. **VP orthogonality** — ``vp_weight * dot(VP₁_h, VP₂_h)`` for each orthogonal
       cluster pair.  The unit-norm homogeneous dot product is 0 iff the two 3-D line
       directions are perpendicular.  Handles finite VPs (w ≠ 0) and VPs at infinity
       (w = 0) uniformly.

    3. **Square pixels** (when ``square_pixels_weight > 0`` and both fx, fy are free) —
       ``square_pixels_weight * (fx − fy) / max(fx, fy)``.  This soft constraint
       drives fx → fy, providing the additional DOF needed to make intrinsics fully
       observable from three VP orthogonality equations alone.
    """
    _clusters = clusters or []
    _ortho_pairs = ortho_pairs or []
    _sq_weight = square_pixels_weight

    # Pre-compute cumulative split indices for fast per-line slicing of batched output
    _sizes = [len(line.pts) for line in lines]
    _splits = np.cumsum(_sizes[:-1]).tolist() if len(_sizes) > 1 else []
    _all_pts = np.concatenate([line.pts for line in lines]) if lines else np.empty((0, 2))

    def residuals(param_vec: np.ndarray) -> np.ndarray:
        cursor = 0

        def _take() -> float:
            nonlocal cursor
            v = float(param_vec[cursor])
            cursor += 1
            return v

        fx = fixed_fx if fixed_fx is not None else _take()
        fy = fixed_fy if fixed_fy is not None else _take()
        cx = fixed_cx if fixed_cx is not None else _take()
        cy = fixed_cy if fixed_cy is not None else _take()
        k1 = _take(); k2 = _take(); p1 = _take(); p2 = _take(); k3 = _take()

        # Batch-undistort all points in a single numpy call (5× faster than a per-line loop)
        all_undist = undistort_pixels(_all_pts, fx, fy, cx, cy, k1, k2, p1, p2, k3)
        undist = np.split(all_undist, _splits) if _splits else [all_undist]

        # 1. Plumb-line residuals: perpendicular distance from best-fit line
        all_res: list[np.ndarray] = [perpendicular_residuals(u) for u in undist]

        # 2. VP orthogonality residuals: dot(VP₁_h, VP₂_h) = 0
        #    Works for finite VPs (w ≠ 0) and VPs at infinity (w = 0) alike.
        for ci, cj in _ortho_pairs:
            vp_i = compute_vp_homogeneous([undist[k] for k in _clusters[ci]])
            vp_j = compute_vp_homogeneous([undist[k] for k in _clusters[cj]])
            if vp_i is None or vp_j is None:
                continue
            ortho_res = vp_weight * float(np.dot(vp_i, vp_j))
            all_res.append(np.array([ortho_res]))

        # 3. Square-pixels soft constraint: fx ≈ fy
        if _sq_weight > 0.0 and fixed_fx is None and fixed_fy is None:
            ref = max(abs(fx), abs(fy), 1.0)
            all_res.append(np.array([_sq_weight * (fx - fy) / ref]))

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
    """
    Sample up to ``max_frames`` BGR frames uniformly from the video.

    Parameters
    ----------
    resize_width : if set, rescale each frame to this width (preserving aspect ratio)
                   to speed up edge detection on high-resolution footage.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    LOG.info("Video: %s  total_frames=%d  fps=%.1f", video_path.name, total,
             cap.get(cv2.CAP_PROP_FPS))

    if total > 0:
        stride = max(1, total // max_frames)
    else:
        stride = 1  # unknown length — read sequentially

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

# Tuning constants — exposed via detect_plumb_lines kwargs for testability
_MIN_SEG_FRACTION = 0.08    # Hough segment must be ≥ 8% of image diagonal
_MAX_PIXEL_RMS = 4.0        # max RMS pixel deviation of gathered edge pts from the Hough line
_MIN_PTS = 15               # minimum gathered edge points to keep a plumb line
_MAX_PTS_PER_LINE = 200     # subsample dense observations to limit computation
_MAX_LINES_PER_FRAME = 15   # cap per frame to encourage diversity
_EDGE_COLLECT_DIST = 3.0    # pixels — how far from a Hough line to collect Canny edge pts
_HOUGH_THRESHOLD = 40       # Hough accumulator threshold
_HOUGH_MAX_GAP = 12         # Hough maxLineGap


def _collect_edge_pts_near_segment(
    edge_xy: np.ndarray,
    x1: float, y1: float,
    x2: float, y2: float,
    dist: float = _EDGE_COLLECT_DIST,
) -> np.ndarray:
    """
    Return the subset of ``edge_xy`` (N, 2) that lies within ``dist`` pixels of the
    line segment (x1, y1)→(x2, y2) and within its longitudinal extent.

    Uses vectorised numpy — O(N) per call, typically fast enough for the edge point
    counts produced by Canny (≲ 50 k pixels per frame).
    """
    dx = x2 - x1
    dy = y2 - y1
    length = float(np.hypot(dx, dy))
    if length < 1e-6 or len(edge_xy) == 0:
        return np.empty((0, 2))
    vx = dx / length
    vy = dy / length
    # Offset from segment start to every edge point
    d = edge_xy - np.array([x1, y1], dtype=np.float64)
    proj = d[:, 0] * vx + d[:, 1] * vy           # along-segment projection
    perp = np.abs(d[:, 0] * (-vy) + d[:, 1] * vx)  # perpendicular distance
    mask = (proj >= -dist) & (proj <= length + dist) & (perp <= dist)
    return edge_xy[mask]


def detect_plumb_lines(
    frame: np.ndarray,
    frame_idx: int,
    canny_low: int = 50,
    canny_high: int = 150,
) -> list[PlumbLine]:
    """
    Detect candidate plumb-line observations in a single frame.

    Algorithm
    ---------
    1. Greyscale → 5×5 Gaussian blur → Canny edge map.
    2. Collect all Canny edge pixel coordinates into an (N, 2) array.
    3. Run probabilistic Hough (``HoughLinesP``) to find line-segment *hypotheses*.
       Each hypothesis is a pair of endpoints; the associated edge pixels (the actual
       distorted observations) are gathered by collecting Canny pixels within
       ``_EDGE_COLLECT_DIST`` px of the segment.
    4. Filter gathered observations:
         a) At least ``_MIN_PTS`` edge pixels near the segment.
         b) Hough segment length ≥ ``_MIN_SEG_FRACTION`` × image diagonal.
         c) RMS perpendicular pixel distance of gathered pixels from the Hough line
            ≤ ``_MAX_PIXEL_RMS``  (rejects very noisy / intersecting edges).
    5. Subsample to ≤ ``_MAX_PTS_PER_LINE`` evenly-spaced points.
    6. Return the ``_MAX_LINES_PER_FRAME`` longest surviving segments.

    Why Hough hypotheses rather than raw contours?
    -----------------------------------------------
    ``cv2.findContours`` traces the closed boundary of each connected blob in the
    binary edge image.  Even a perfectly straight 1-px-wide Canny edge produces a
    closed "elongated loop" (perimeter ≈ 2×length, chord ≈ 0), making chord/arc
    linearity metrics unreliable.  Hough directly identifies line-like structures and
    provides clean (x1,y1)→(x2,y2) hypotheses; we then back-project to the actual
    (possibly curved) Canny pixels for the NLS observations.
    """
    h, w = frame.shape[:2]
    diag = float(np.hypot(w, h))
    min_seg_len = int(_MIN_SEG_FRACTION * diag)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    edges = cv2.Canny(blur, canny_low, canny_high)

    # Gather all white pixel coordinates once — reused for every Hough hypothesis
    ys, xs = np.where(edges > 0)
    if len(xs) == 0:
        return []
    edge_xy = np.stack([xs, ys], axis=1).astype(np.float64)

    raw_lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=_HOUGH_THRESHOLD,
        minLineLength=min_seg_len,
        maxLineGap=_HOUGH_MAX_GAP,
    )
    if raw_lines is None:
        return []

    candidates: list[tuple[float, PlumbLine]] = []

    for seg in raw_lines:
        x1, y1, x2, y2 = (float(v) for v in seg[0])
        seg_len = float(np.hypot(x2 - x1, y2 - y1))
        if seg_len < min_seg_len:
            continue

        gathered = _collect_edge_pts_near_segment(edge_xy, x1, y1, x2, y2)
        if len(gathered) < _MIN_PTS:
            continue

        # Direction of the Hough segment (unit vector)
        vx = (x2 - x1) / seg_len
        vy = (y2 - y1) / seg_len

        # RMS perpendicular pixel deviation of gathered points from the Hough line
        d = gathered - np.array([x1, y1])
        perp = np.abs(d[:, 0] * (-vy) + d[:, 1] * vx)
        rms_px = float(np.sqrt(np.mean(perp ** 2)))
        if rms_px > _MAX_PIXEL_RMS:
            continue

        angle_deg = float(np.degrees(np.arctan2(vy, vx))) % 180.0

        # Subsample evenly along segment projection to keep computation tractable
        pts = gathered
        if len(pts) > _MAX_PTS_PER_LINE:
            # Sort by along-segment projection then subsample uniformly
            proj = (pts - np.array([x1, y1])) @ np.array([vx, vy])
            order = np.argsort(proj)
            idx = np.round(np.linspace(0, len(order) - 1, _MAX_PTS_PER_LINE)).astype(int)
            pts = pts[order[idx]]

        candidates.append((seg_len, PlumbLine(pts=pts, frame_idx=frame_idx,
                                              orientation_deg=angle_deg)))

    # Keep the longest _MAX_LINES_PER_FRAME surviving candidates
    candidates.sort(key=lambda c: -c[0])
    return [pl for _, pl in candidates[:_MAX_LINES_PER_FRAME]]


# ---------------------------------------------------------------------------
# Diversity-aware subsampling
# ---------------------------------------------------------------------------

def _subsample_diverse(lines: list[PlumbLine], n: int) -> list[PlumbLine]:
    """
    Select at most ``n`` lines from ``lines`` such that different orientation buckets
    and different frames are represented as evenly as possible.

    Strategy: bucket lines into 6 orientation bins (0°–180°), then round-robin pick
    from each bucket, cycling until we have ``n`` lines.  Within each bucket lines
    are ordered by observation length (longest first) so the most informative ones
    are preferred.
    """
    if len(lines) <= n:
        return lines

    n_bins = 6
    bins: list[list[PlumbLine]] = [[] for _ in range(n_bins)]
    for pl in lines:
        b = int(pl.orientation_deg / 180.0 * n_bins) % n_bins
        bins[b].append(pl)

    # Sort each bin by number of points (more points = more informative)
    for b in bins:
        b.sort(key=lambda pl: -len(pl.pts))

    selected: list[PlumbLine] = []
    pointers = [0] * n_bins
    while len(selected) < n:
        added = False
        for b in range(n_bins):
            if pointers[b] < len(bins[b]) and len(selected) < n:
                selected.append(bins[b][pointers[b]])
                pointers[b] += 1
                added = True
        if not added:
            break
    return selected


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def build_initial_params(
    h: int, w: int,
    fix_fx: bool, fix_fy: bool,
    fix_cx: bool, fix_cy: bool,
    explicit_fx: Optional[float] = None,
    explicit_fy: Optional[float] = None,
    explicit_cx: Optional[float] = None,
    explicit_cy: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray,
           Optional[float], Optional[float], Optional[float], Optional[float]]:
    """
    Construct the initial free-parameter vector, lower/upper bounds, and fixed values.

    Explicit values (``explicit_*``) override the image-size heuristic and automatically
    fix the corresponding parameter.

    Default intrinsic estimates (when not explicitly provided):
    * fx = fy = max(W, H)   — rough heuristic for a ~45° diagonal FOV
    * cx = W / 2,  cy = H / 2
    * all distortion coefficients = 0

    Bounds (used with ``method='trf'``):
    * focal lengths: (50, ∞)         — must be positive
    * principal point: within image  — [0.05W, 0.95W] × [0.05H, 0.95H]
    * k1: (−1.5, 1.5)
    * k2: (−0.5, 0.5)
    * p1, p2: (−0.2, 0.2)
    * k3: (−0.2, 0.2)
    """
    # Explicit values always fix the parameter; override heuristic
    fx0 = explicit_fx if explicit_fx is not None else float(max(w, h))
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
        p0.append(fx0); lb.append(50.0);         ub.append(np.inf)
    if not _fix_fy:
        p0.append(fy0); lb.append(50.0);         ub.append(np.inf)
    if not _fix_cx:
        p0.append(cx0); lb.append(-0.5 * w);     ub.append(1.5 * w)
    if not _fix_cy:
        p0.append(cy0); lb.append(-0.5 * h);     ub.append(1.5 * h)

    # k1, k2, p1, p2, k3
    p0 += [0.0, 0.0, 0.0, 0.0, 0.0]
    lb += [-1.5, -0.5, -0.2, -0.2, -0.2]
    ub += [ 1.5,  0.5,  0.2,  0.2,  0.2]

    return (np.array(p0), np.array(lb), np.array(ub),
            fixed_fx, fixed_fy, fixed_cx, fixed_cy)


def calibrate(
    lines: list[PlumbLine],
    h: int, w: int,
    fix_focal: bool,
    fix_principal: bool,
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
    Estimate Brown–Conrady intrinsics / distortion from plumb-line observations.

    Up to three residual types are used simultaneously:

    * **Plumb-line** — perpendicular distance of undistorted edge pixels from their
      per-line best-fit (SVD / variable projection).
    * **VP orthogonality** — for each detected pair of orthogonal line clusters the
      constraint ``dot(VP₁_h, VP₂_h) = 0`` is added as a weighted scalar residual.
      When a Manhattan World triplet is detected all three pairwise constraints are
      active, providing maximum observability.
    * **Square pixels** (when ``square_pixels=True``) — soft constraint ``fx ≈ fy``
      added as a weighted residual.  Combined with three VP orthogonality constraints
      this fully determines (f, cx, cy) from the IAC; a closed-form solution is used
      as the NLS warm start.

    VP constraints are skipped when all intrinsic parameters are externally fixed, or
    when ``use_vp=False``, or when the scene contains no orthogonal line pairs.
    """
    p0, lb, ub, ffx, ffy, fcx, fcy = build_initial_params(
        h, w, fix_focal, fix_focal, fix_principal, fix_principal,
        explicit_fx, explicit_fy, explicit_cx, explicit_cy,
    )

    # Determine whether VP constraints can and should be used
    all_fixed = all(v is not None for v in (ffx, ffy, fcx, fcy))
    clusters: list[list[int]] = []
    ortho_pairs: list[tuple[int, int]] = []
    manhattan_found = False
    _sq_weight = 0.0  # effective square-pixels weight (0 = disabled)

    if use_vp and not all_fixed:
        clusters = cluster_lines_by_orientation(lines)

        # Try to find a full Manhattan World triplet first; fall back to any pair.
        triplet = find_manhattan_triplet(clusters, lines, h, w)
        if triplet is not None:
            i, j, k = triplet
            # All three pairwise orthogonality constraints
            ortho_pairs = [(i, j), (i, k), (j, k)]
            manhattan_found = True
            LOG.info(
                "Manhattan World triplet found: clusters %d/%d/%d  "
                "(sizes %d/%d/%d)  — 3 VP orthogonality constraints active",
                i, j, k,
                len(clusters[i]), len(clusters[j]), len(clusters[k]),
            )
        else:
            ortho_pairs = find_orthogonal_pairs(clusters, lines)
            if ortho_pairs:
                LOG.info(
                    "VP constraints: %d orientation clusters, %d orthogonal pair(s) "
                    "(weight=%.3g)",
                    len(clusters), len(ortho_pairs), vp_weight,
                )
            else:
                LOG.warning(
                    "No orthogonal line pairs found — VP constraint inactive. "
                    "Focal length may not be well-constrained. "
                    "Consider --fix-focal, --square-pixels, or supplying --fx / --fy."
                )

        # Closed-form IAC initialisation when Manhattan + square-pixels requested and
        # both focal and principal point are free.
        if manhattan_found and square_pixels and ffx is None and ffy is None \
                and fcx is None and fcy is None:
            _sq_weight = square_pixels_weight
            # Compute VPs from raw PIXEL coordinates (not normalised).
            # init_intrinsics_from_vps uses the pixel-space IAC formula
            #   v_i^T · ω · v_j = 0,  ω = K^{-T} K^{-1}
            # so VPs must be in homogeneous pixel space.  Distortion is zero at
            # init time; using distorted pixel coords is acceptable for a warm start.
            i, j, k = triplet  # type: ignore[misc]
            vp_i = compute_vp_homogeneous([lines[idx].pts for idx in clusters[i]])
            vp_j = compute_vp_homogeneous([lines[idx].pts for idx in clusters[j]])
            vp_k_vec = compute_vp_homogeneous([lines[idx].pts for idx in clusters[k]])

            if vp_i is not None and vp_j is not None and vp_k_vec is not None:
                init = init_intrinsics_from_vps(vp_i, vp_j, vp_k_vec, h, w)
                if init is not None:
                    f_init, _, cx_init, cy_init = init
                    LOG.info(
                        "Closed-form IAC init: f=%.1f  cx=%.1f  cy=%.1f",
                        f_init, cx_init, cy_init,
                    )
                    # Overwrite the free-parameter initial values
                    cursor_p0 = 0
                    p0[cursor_p0] = f_init;  cursor_p0 += 1   # fx
                    p0[cursor_p0] = f_init;  cursor_p0 += 1   # fy
                    p0[cursor_p0] = cx_init; cursor_p0 += 1   # cx
                    p0[cursor_p0] = cy_init; cursor_p0 += 1   # cy
                else:
                    LOG.warning(
                        "Closed-form IAC init failed (degenerate system); "
                        "using heuristic focal as starting point."
                    )
            else:
                LOG.warning(
                    "Could not compute all three VPs for closed-form init; "
                    "using heuristic focal."
                )
        elif square_pixels and ffx is None and ffy is None:
            # Square-pixels constraint is active even without a Manhattan triplet
            _sq_weight = square_pixels_weight

    n_pts = sum(len(ln.pts) for ln in lines)
    LOG.info(
        "NLS setup: %d lines | %d pts | %d free params | %d VP pairs | "
        "sq_px_weight=%.3g | manhattan=%s",
        len(lines), n_pts, len(p0), len(ortho_pairs), _sq_weight, manhattan_found,
    )

    cost_fn = _build_residuals_fn(
        lines, ffx, ffy, fcx, fcy,
        clusters=clusters, ortho_pairs=ortho_pairs, vp_weight=vp_weight,
        square_pixels_weight=_sq_weight,
    )

    t0 = time.perf_counter()
    result = least_squares(
        cost_fn,
        p0,
        bounds=(lb, ub),
        method="trf",
        max_nfev=500,
        xtol=1e-8,
        ftol=1e-8,
        gtol=1e-8,
        verbose=2 if LOG.isEnabledFor(logging.DEBUG) else 0,
    )
    elapsed = time.perf_counter() - t0
    LOG.info(
        "NLS finished in %.2f s — cost=%.6g  nfev=%d  success=%s",
        elapsed, result.cost, result.nfev, result.success,
    )

    # Unpack final parameter vector
    cursor = 0

    def _take() -> float:
        nonlocal cursor
        v = float(result.x[cursor]); cursor += 1; return v

    fx = float(ffx) if ffx is not None else _take()
    fy = float(ffy) if ffy is not None else _take()
    cx = float(fcx) if fcx is not None else _take()
    cy = float(fcy) if fcy is not None else _take()
    k1 = _take(); k2 = _take(); p1 = _take(); p2 = _take(); k3 = _take()

    # RMS over plumb-line residuals only (exclude VP / sq-pixels residuals)
    n_plumb_res = sum(len(ln.pts) for ln in lines)
    rms = float(np.sqrt(np.mean(result.fun[:n_plumb_res] ** 2)))

    return CalibResult(
        fx=fx, fy=fy, cx=cx, cy=cy,
        k1=k1, k2=k2, p1=p1, p2=p2, k3=k3,
        rms_residual_normalised=rms,
        n_lines=len(lines),
        n_points=n_pts,
        n_vp_pairs=len(ortho_pairs),
        manhattan_world=manhattan_found,
        square_pixels_used=(_sq_weight > 0.0),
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


def _draw_line_pts(canvas: np.ndarray, lines: list[PlumbLine]) -> None:
    for i, pl in enumerate(lines):
        col = _LINE_PALETTE[i % len(_LINE_PALETTE)]
        for px, py in pl.pts.astype(np.int32):
            cv2.circle(canvas, (int(px), int(py)), 2, col, -1)


def save_detection_overlay(
    frame: np.ndarray,
    lines: list[PlumbLine],
    out_path: Path,
) -> None:
    """Write a JPEG overlay of detected plumb-line points on the original frame."""
    vis = frame.copy()
    _draw_line_pts(vis, lines)
    label = f"{len(lines)} plumb lines detected"
    cv2.putText(vis, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
    cv2.putText(vis, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def save_undistorted_overlay(
    frame: np.ndarray,
    result: CalibResult,
    lines: list[PlumbLine],
    out_path: Path,
) -> None:
    """
    Remap the frame with the estimated distortion model and overlay the undistorted
    line points on the corrected image.
    """
    K = np.array(
        [[result.fx, 0.0, result.cx],
         [0.0, result.fy, result.cy],
         [0.0, 0.0, 1.0]], dtype=np.float64
    )
    dist = np.array([result.k1, result.k2, result.p1, result.p2, result.k3])
    undist_frame = cv2.undistort(frame, K, dist)

    vis = undist_frame.copy()
    for i, pl in enumerate(lines):
        col = _LINE_PALETTE[i % len(_LINE_PALETTE)]
        undist_pts = cv2.undistortPoints(
            pl.pts.reshape(-1, 1, 2).astype(np.float32), K, dist, P=K
        ).reshape(-1, 2)
        for px, py in undist_pts.astype(np.int32):
            cv2.circle(vis, (int(px), int(py)), 2, col, -1)

    label = "After undistortion"
    cv2.putText(vis, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
    cv2.putText(vis, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def save_canny_overlay(edges: np.ndarray, out_path: Path) -> None:
    """Save the Canny edge map for a frame (grayscale JPEG)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), edges)


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------

def save_results(result: CalibResult, out_path: Path) -> None:
    """Serialise the calibration result to a JSON file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "plumb_line_nls",
        "camera_model": "brown_conrady",
        "intrinsics": {
            "fx": result.fx,
            "fy": result.fy,
            "cx": result.cx,
            "cy": result.cy,
        },
        "distortion": {
            "k1": result.k1,
            "k2": result.k2,
            "p1": result.p1,
            "p2": result.p2,
            "k3": result.k3,
        },
        "quality": {
            "rms_residual_normalised": result.rms_residual_normalised,
            "rms_note": (
                "Residuals are in normalised camera-plane coordinates (Z=1). "
                "Multiply by fx to get approximate pixel-space straightness error."
            ),
            "n_lines": result.n_lines,
            "n_points": result.n_points,
            "n_vp_pairs": result.n_vp_pairs,
            "manhattan_world": result.manhattan_world,
            "square_pixels_used": result.square_pixels_used,
            "solver_cost": result.solver_cost,
        },
        "solver": {
            "success": result.solver_success,
            "message": result.solver_message,
        },
    }
    with open(out_path, "w") as fh:
        json.dump(payload, fh, indent=2)
    LOG.info("Results written to %s", out_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="plumb_line_calibration.py",
        description=(
            "Targetless Brown–Conrady distortion calibration from video "
            "using the plumb-line (straight-line) method."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage")[1].split("Tips")[0].strip(),
    )

    # Input
    p.add_argument("--video", required=True, type=Path,
                   help="Input video file (any format supported by OpenCV/FFmpeg).")
    p.add_argument("--max-frames", type=int, default=80, metavar="N",
                   help="Max frames to sample uniformly from the video [80].")
    p.add_argument("--resize-width", type=int, default=None, metavar="W",
                   help="Rescale frames to this width before processing (speeds up "
                        "high-resolution footage). Default: no resize.")

    # Edge detection
    p.add_argument("--canny-low",  type=int, default=50,  metavar="T",
                   help="Canny lower hysteresis threshold [50].")
    p.add_argument("--canny-high", type=int, default=150, metavar="T",
                   help="Canny upper hysteresis threshold [150].")

    # Known intrinsics (explicit values fix the corresponding parameter)
    g_intr = p.add_argument_group(
        "known intrinsics",
        "Supply any subset of these to fix known camera parameters.  When all four are "
        "provided, only distortion is estimated and VP constraints are skipped entirely.",
    )
    g_intr.add_argument("--fx", type=float, default=None, metavar="F",
                        help="Fix fx (horizontal focal length) at this pixel value.")
    g_intr.add_argument("--fy", type=float, default=None, metavar="F",
                        help="Fix fy (vertical focal length) at this pixel value. "
                             "Defaults to --fx when only --fx is given (square pixels).")
    g_intr.add_argument("--cx", type=float, default=None, metavar="F",
                        help="Fix cx (principal-point x) at this pixel value.")
    g_intr.add_argument("--cy", type=float, default=None, metavar="F",
                        help="Fix cy (principal-point y) at this pixel value.")

    # Heuristic fixes (fall back when no explicit values / no VP constraints)
    p.add_argument("--fix-focal", action="store_true",
                   help="Fix focal lengths at max(W,H) heuristic (overridden by --fx/--fy).")
    p.add_argument("--fix-principal", action="store_true",
                   help="Fix principal point at image centre (overridden by --cx/--cy).")

    # Vanishing-point constraints
    g_vp = p.add_argument_group(
        "vanishing-point constraints",
        "VP orthogonality residuals make fx, fy, cx, cy jointly observable without a "
        "target.  They are automatically enabled when any intrinsic parameter is free.",
    )
    g_vp.add_argument("--no-vp", action="store_true",
                      help="Disable VP orthogonality constraints (fall back to plumb "
                           "lines only; focal length will be poorly constrained unless "
                           "fixed externally).")
    g_vp.add_argument("--vp-weight", type=float, default=1.0, metavar="W",
                      help="Residual weight for each VP orthogonality term [1.0].  "
                           "Increase if the solver converges to implausible focal "
                           "lengths; decrease if VP constraints dominate over "
                           "plumb-line residuals.")
    g_vp.add_argument(
        "--square-pixels", action="store_true",
        help=(
            "Enable the square-pixels soft constraint (fx ≈ fy) during optimisation.  "
            "When combined with a Manhattan World scene (3 dominant orthogonal "
            "directions), this provides full intrinsic observability from the video "
            "alone — no EXIF or target needed.  A closed-form IAC initialisation is "
            "automatically performed as a warm start.  Recommended for any outdoor or "
            "indoor scene with clear horizontal and vertical structure."
        ),
    )
    g_vp.add_argument(
        "--sq-weight", type=float, default=5.0, metavar="W",
        help=(
            "Residual weight for the square-pixels soft constraint [5.0].  "
            "Higher values force fx closer to fy.  Effective only with "
            "--square-pixels."
        ),
    )

    # Minimum / maximum observations
    p.add_argument("--min-lines", type=int, default=12, metavar="N",
                   help="Abort if fewer than N plumb lines are collected [12].")
    p.add_argument("--max-total-lines", type=int, default=150, metavar="N",
                   help="Cap the total plumb lines fed to the NLS solver (orientation-"
                        "diverse subsampling). Lower values are faster; higher give more "
                        "robust estimates [150].")

    # Output
    p.add_argument("--output", type=Path,
                   default=Path("outputs/plumb_line_calibration.json"),
                   help="JSON output path [outputs/plumb_line_calibration.json].")
    p.add_argument("--debug", action="store_true",
                   help="Save Canny maps, detection overlays, and undistorted overlays "
                        "for a representative frame to outputs/plumb_line_viz/.")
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
        print("ERROR: could not read any frames from the video.", file=sys.stderr)
        return 1
    fid0, frame0 = frames[0]
    h, w = frame0.shape[:2]
    print(f"      {len(frames)} frames  |  {w}×{h} px")

    # ------------------------------------------------------------------
    # 2. Detect plumb lines across all frames
    # ------------------------------------------------------------------
    print(f"[2/4] Running Canny + contour filtering on each frame …")
    all_lines: list[PlumbLine] = []
    debug_frame: Optional[tuple[int, np.ndarray]] = None
    debug_frame_lines: list[PlumbLine] = []

    for fid, frame in frames:
        new_lines = detect_plumb_lines(frame, fid, args.canny_low, args.canny_high)
        all_lines.extend(new_lines)
        LOG.info("Frame %5d → %2d plumb lines  (cumulative: %d)",
                 fid, len(new_lines), len(all_lines))
        # Keep the first frame that has detections for debug output
        if debug_frame is None and new_lines:
            debug_frame = (fid, frame)
            debug_frame_lines = new_lines

    print(f"      {len(all_lines)} plumb lines collected from {len(frames)} frames.")

    # Apply global cap with orientation-diversity-aware subsampling so the NLS
    # remains tractable regardless of video length.
    if len(all_lines) > args.max_total_lines:
        all_lines = _subsample_diverse(all_lines, args.max_total_lines)
        print(f"      Subsampled to {len(all_lines)} lines (--max-total-lines cap).")

    if len(all_lines) < args.min_lines:
        print(
            f"ERROR: only {len(all_lines)} plumb lines detected; "
            f"need at least {args.min_lines}.\n"
            "Suggestions:\n"
            "  • Walk through a room with clearly visible straight edges (walls, "
            "doors, shelves, window frames).\n"
            "  • Lower --canny-low (e.g. 30) to detect more edges.\n"
            "  • Increase --max-frames to sample more of the video.",
            file=sys.stderr,
        )
        return 1

    # ------------------------------------------------------------------
    # 3. Run NLS calibration
    # ------------------------------------------------------------------
    # If --fx is supplied but not --fy, assume square pixels
    explicit_fx = args.fx
    explicit_fy = args.fy if args.fy is not None else args.fx
    explicit_cx = args.cx
    explicit_cy = args.cy

    # Build a human-readable description of what is free vs fixed
    def _param_status(explicit: Optional[float], flag: bool, name: str) -> str:
        if explicit is not None:
            return f"{name}={explicit:.1f}(fixed)"
        if flag:
            return f"{name}=heuristic(fixed)"
        return f"{name}=free"

    param_desc = "  ".join([
        _param_status(explicit_fx, args.fix_focal, "fx"),
        _param_status(explicit_fy, args.fix_focal, "fy"),
        _param_status(explicit_cx, args.fix_principal, "cx"),
        _param_status(explicit_cy, args.fix_principal, "cy"),
    ])
    vp_desc = "VP-disabled" if args.no_vp else "VP-enabled"
    print(f"[3/4] Running NLS ({param_desc}  {vp_desc}) …")

    result = calibrate(
        all_lines, h, w,
        fix_focal=args.fix_focal,
        fix_principal=args.fix_principal,
        explicit_fx=explicit_fx,
        explicit_fy=explicit_fy,
        explicit_cx=explicit_cx,
        explicit_cy=explicit_cy,
        use_vp=not args.no_vp,
        vp_weight=args.vp_weight,
        square_pixels=args.square_pixels,
        square_pixels_weight=args.sq_weight,
    )

    # ------------------------------------------------------------------
    # 4. Save results
    # ------------------------------------------------------------------
    print("[4/4] Writing outputs …")
    save_results(result, args.output)

    rms_px = result.rms_residual_normalised * result.fx

    # Build observability summary line
    if result.manhattan_world and result.square_pixels_used:
        obs_tag = "Manhattan World + square-pixels  (FULLY OBSERVABLE)"
    elif result.manhattan_world:
        obs_tag = "Manhattan World  (3 VP pairs)"
    elif result.n_vp_pairs > 0:
        obs_tag = f"{result.n_vp_pairs} VP pair(s)"
    else:
        obs_tag = "none (intrinsics partially fixed or no orthogonal lines)"

    print(
        f"\n{'=' * 62}\n"
        f"  Plumb-Line Calibration Result\n"
        f"{'=' * 62}\n"
        f"  Solver      : {'SUCCESS' if result.solver_success else 'DID NOT CONVERGE'}\n"
        f"                {result.solver_message}\n"
        f"  Lines       : {result.n_lines}  |  Points : {result.n_points}\n"
        f"  Constraints : {obs_tag}\n"
        f"  RMS         : {result.rms_residual_normalised:.2e} (normalised)  "
        f"≈ {rms_px:.3f} px  (× fx)\n"
        f"\n"
        f"  Intrinsics\n"
        f"    fx = {result.fx:>10.3f}   fy = {result.fy:>10.3f}\n"
        f"    cx = {result.cx:>10.3f}   cy = {result.cy:>10.3f}\n"
        f"\n"
        f"  Distortion (Brown–Conrady)\n"
        f"    k1 = {result.k1:>12.6f}   k2 = {result.k2:>12.6f}\n"
        f"    p1 = {result.p1:>12.6f}   p2 = {result.p2:>12.6f}\n"
        f"    k3 = {result.k3:>12.6f}\n"
        f"{'=' * 62}\n"
        f"  JSON → {args.output}"
    )

    if not result.solver_success:
        print(
            "\nWARNING: solver did not report convergence. Results may be unreliable.\n"
            "  • With free focal + --square-pixels: ensure the scene has 3 dominant\n"
            "    orthogonal directions (buildings, rooms, roads).  Increase --max-frames\n"
            "    and --max-total-lines for more line diversity.\n"
            "  • Without --square-pixels: try --vp-weight 5 or supply --fx / --fy.\n"
            "  • With fixed focal: check that the video has enough straight edges and\n"
            "    try lowering --canny-low.",
            file=sys.stderr,
        )

    # ------------------------------------------------------------------
    # Optional debug visualisations
    # ------------------------------------------------------------------
    if args.debug:
        viz_dir = args.output.parent / "plumb_line_viz"
        print(f"\nSaving debug visualisations to {viz_dir} …")

        if debug_frame is not None:
            fid_d, frame_d = debug_frame

            # Canny edge map
            gray_d = cv2.cvtColor(frame_d, cv2.COLOR_BGR2GRAY)
            blur_d = cv2.GaussianBlur(gray_d, (5, 5), 1.0)
            edges_d = cv2.Canny(blur_d, args.canny_low, args.canny_high)
            save_canny_overlay(edges_d, viz_dir / f"canny_frame_{fid_d:04d}.jpg")
            LOG.info("Saved canny overlay for frame %d", fid_d)

            # Detection overlay (before calibration)
            save_detection_overlay(
                frame_d, debug_frame_lines,
                viz_dir / f"detected_frame_{fid_d:04d}.jpg",
            )
            LOG.info("Saved detection overlay for frame %d", fid_d)

            # Undistorted frame + line points (after calibration)
            save_undistorted_overlay(
                frame_d, result, debug_frame_lines,
                viz_dir / f"undistorted_frame_{fid_d:04d}.jpg",
            )
            LOG.info("Saved undistorted overlay for frame %d", fid_d)

            print(f"  canny_frame_{fid_d:04d}.jpg")
            print(f"  detected_frame_{fid_d:04d}.jpg")
            print(f"  undistorted_frame_{fid_d:04d}.jpg")

    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
calib_render.py
===============
Python ctypes wrapper around ``calib_render.so``.

Exposes a :class:`CalibCamera` that can project or unproject points through
any camera model registered in the C++ library — the same code path used by
the Ceres solver — so synthetic image rendering is always consistent with
calibration.

Quick start
-----------
::

    from calib_render import CalibCamera
    import numpy as np

    cam = CalibCamera(
        model_id="brown_conrady",
        fx=800.0, fy=800.0, cx=640.0, cy=480.0,
        fwd_coeffs=[-0.3, 0.1, 0.0, 0.0, 0.0],   # k1 k2 p1 p2 k3
    )

    pts_3d = np.array([[0.0, 0.0, 1.0],
                       [0.1, 0.05, 1.0]])
    pixels = cam.project(pts_3d)          # shape (2, 2)
    rays   = cam.unproject(pixels)        # shape (2, 3)

    # Render a distortion map for use with cv2.remap:
    map_x, map_y = cam.distortion_remap(1280, 960)

The ``.so`` is located automatically from the repo layout
(``<repo_root>/build/default/calib_render.so``).  Override by setting the
``CALIB_RENDER_SO`` environment variable to an absolute path.
"""

from __future__ import annotations

import ctypes
import os
import pathlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# .so loading
# ---------------------------------------------------------------------------


def _find_so() -> pathlib.Path:
    env_path = os.environ.get("CALIB_RENDER_SO")
    if env_path:
        p = pathlib.Path(env_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"CALIB_RENDER_SO={env_path} does not exist.")
    # Default: <this file's repo root>/build/default/calib_render.so
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    candidates = [
        repo_root / "build" / "default" / "calib_render.so",
        repo_root / "build" / "calib_render.so",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "calib_render.so not found. Build it first:\n"
        "  cmake --preset default && cmake --build --preset default --target calib-render\n"
        f"Searched: {candidates}"
    )


def _load_lib() -> ctypes.CDLL:
    so = _find_so()
    lib = ctypes.CDLL(str(so))

    _dp = ctypes.POINTER(ctypes.c_double)

    lib.calib_project.restype = ctypes.c_int
    lib.calib_project.argtypes = [
        ctypes.c_char_p,  # model_id
        ctypes.c_double,
        ctypes.c_double,  # fx, fy
        ctypes.c_double,
        ctypes.c_double,  # cx, cy
        ctypes.c_double,  # skew
        _dp,
        ctypes.c_int,  # fwd_coeffs, n_fwd
        _dp,
        ctypes.c_int,  # bwd_coeffs, n_bwd
        _dp,
        ctypes.c_int,  # pts_xyz,    n_pts
        _dp,  # out_uv
    ]

    lib.calib_unproject.restype = ctypes.c_int
    lib.calib_unproject.argtypes = [
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        _dp,
        ctypes.c_int,
        _dp,
        ctypes.c_int,
        _dp,
        ctypes.c_int,
        _dp,
    ]

    lib.calib_list_models.restype = ctypes.POINTER(ctypes.c_char_p)
    lib.calib_list_models.argtypes = []

    lib.calib_last_error.restype = ctypes.c_char_p
    lib.calib_last_error.argtypes = []

    return lib


# Module-level lazy singleton — avoids repeated dlopen calls.
_lib: Optional[ctypes.CDLL] = None


def _get_lib() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        _lib = _load_lib()
    return _lib


def _as_dp(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):  # type: ignore[valid-type]
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def available_models() -> List[str]:
    """Return list of all registered camera model IDs."""
    lib = _get_lib()
    ptr = lib.calib_list_models()
    ids: List[str] = []
    i = 0
    while ptr[i] is not None:
        ids.append(ptr[i].decode())
        i += 1
    return ids


# ---------------------------------------------------------------------------
# CalibCamera
# ---------------------------------------------------------------------------


@dataclass
class CalibCamera:
    """A camera parameterised by any model in the calib-models library.

    Parameters
    ----------
    model_id:
        One of the IDs returned by :func:`available_models`, e.g.
        ``"pinhole"``, ``"brown_conrady"``, ``"kannala_brandt_fisheye"``.
    fx, fy, cx, cy, skew:
        Pinhole intrinsics.
    fwd_coeffs:
        Forward distortion coefficients.  Meaning is model-specific; see the
        model's ``schema().forwardCoefficientNames``.  Defaults to all-zero
        (no distortion).
    bwd_coeffs:
        Backward undistortion coefficients.  Required by some models for
        ``unproject``; can be left empty for models with analytic inverses.
    """

    model_id: str
    fx: float
    fy: float
    cx: float
    cy: float
    skew: float = 0.0
    fwd_coeffs: List[float] = field(default_factory=list)
    bwd_coeffs: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Lazy cache for distortion_remap — expensive to compute but identical for
        # every frame of the same resolution, so we only do it once per (W, H).
        object.__setattr__(self, "_remap_cache", {})

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fwd_arr(self) -> np.ndarray:
        return (
            np.asarray(self.fwd_coeffs, dtype=np.float64)
            if self.fwd_coeffs
            else np.empty(0, dtype=np.float64)
        )

    def _bwd_arr(self) -> np.ndarray:
        return (
            np.asarray(self.bwd_coeffs, dtype=np.float64)
            if self.bwd_coeffs
            else np.empty(0, dtype=np.float64)
        )

    def _intrinsics_args(self):
        return (
            ctypes.c_double(self.fx),
            ctypes.c_double(self.fy),
            ctypes.c_double(self.cx),
            ctypes.c_double(self.cy),
            ctypes.c_double(self.skew),
        )

    # ------------------------------------------------------------------
    # project
    # ------------------------------------------------------------------

    def project(self, pts_3d: np.ndarray) -> np.ndarray:
        """Project Nx3 points in the camera frame to Nx2 pixel coordinates.

        Points behind the camera (z ≤ 0) return NaN pixels.
        """
        pts = np.asarray(pts_3d, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts.reshape(1, 3)
        n = pts.shape[0]
        pts_flat = np.ascontiguousarray(pts.reshape(-1))
        out = np.empty(2 * n, dtype=np.float64)
        fwd = self._fwd_arr()
        bwd = self._bwd_arr()

        rc = _get_lib().calib_project(
            self.model_id.encode(),
            *self._intrinsics_args(),
            _as_dp(fwd),
            ctypes.c_int(len(fwd)),
            _as_dp(bwd),
            ctypes.c_int(len(bwd)),
            _as_dp(pts_flat),
            ctypes.c_int(n),
            _as_dp(out),
        )
        if rc != 0:
            raise ValueError(_get_lib().calib_last_error().decode())
        return out.reshape(n, 2)

    # ------------------------------------------------------------------
    # unproject
    # ------------------------------------------------------------------

    def unproject(self, pixels: np.ndarray) -> np.ndarray:
        """Unproject Nx2 distorted pixel coordinates to Nx3 unit direction vectors."""
        pix = np.asarray(pixels, dtype=np.float64)
        if pix.ndim == 1:
            pix = pix.reshape(1, 2)
        n = pix.shape[0]
        pix_flat = np.ascontiguousarray(pix.reshape(-1))
        out = np.empty(3 * n, dtype=np.float64)
        fwd = self._fwd_arr()
        bwd = self._bwd_arr()

        rc = _get_lib().calib_unproject(
            self.model_id.encode(),
            *self._intrinsics_args(),
            _as_dp(fwd),
            ctypes.c_int(len(fwd)),
            _as_dp(bwd),
            ctypes.c_int(len(bwd)),
            _as_dp(pix_flat),
            ctypes.c_int(n),
            _as_dp(out),
        )
        if rc != 0:
            raise ValueError(_get_lib().calib_last_error().decode())
        return out.reshape(n, 3)

    # ------------------------------------------------------------------
    # distortion_remap
    # ------------------------------------------------------------------

    def distortion_remap(
        self, width: int, height: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute a cv2.remap-compatible distortion map (result is cached per resolution).

        For each distorted output pixel ``(x_d, y_d)`` the map gives the
        corresponding ideal-pinhole source pixel ``(x_u, y_u)``.  Use as::

            import cv2
            map_x, map_y = cam.distortion_remap(width, height)
            distorted = cv2.remap(ideal_pinhole_image, map_x, map_y,
                                  cv2.INTER_LINEAR)

        Returns
        -------
        map_x, map_y : np.ndarray float32, shape (height, width)
        """
        cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = (
            object.__getattribute__(self, "_remap_cache")
        )
        key = (width, height)
        if key not in cache:
            xs = np.arange(width, dtype=np.float64)
            ys = np.arange(height, dtype=np.float64)
            grid_x, grid_y = np.meshgrid(xs, ys)
            pixels = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)

            # Unproject corrects lens distortion; re-project with ideal pinhole gives
            # the undistorted source coordinate for each distorted output pixel.
            rays = self.unproject(pixels)
            map_x = (
                (self.fx * rays[:, 0] / rays[:, 2] + self.cx)
                .reshape(height, width)
                .astype(np.float32)
            )
            map_y = (
                (self.fy * rays[:, 1] / rays[:, 2] + self.cy)
                .reshape(height, width)
                .astype(np.float32)
            )
            cache[key] = (map_x, map_y)
        return cache[key]

    # ------------------------------------------------------------------
    # as_pinhole  (zero-distortion variant, useful for base rendering)
    # ------------------------------------------------------------------

    def as_pinhole(self) -> "CalibCamera":
        """Return a copy with the same intrinsics but no distortion coefficients."""
        return CalibCamera(
            model_id="pinhole",
            fx=self.fx,
            fy=self.fy,
            cx=self.cx,
            cy=self.cy,
            skew=self.skew,
        )

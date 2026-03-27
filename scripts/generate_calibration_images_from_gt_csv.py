#!/usr/bin/env python3
"""
Generate synthetic calibration images for every camera profile in
``radial_poly_gt_intrinsics_100.csv`` and every supported target type.

Uses the same rendering path as ``generate_radial_poly_synthetic_dataset.py``
(radial_poly_cam via calib_render) with per-row intrinsics from the CSV.

Default output layout::

    <out-root>/camera_{idx:03d}/{target_id}/images/frame_{n:03d}.png

Planar targets (checkerboard / circular / charuco) default to many frames per camera so poses
vary. DoE is **translation-invariant** in the solver sense used here, so default is **one**
image per camera unless ``--frames-per-doe`` is increased.

Also writes ``<out-root>/manifest.json`` and per-camera ``camera_gt.json`` (CSV row).

This can produce many large PNGs; the default ``tests/test_images/synthetic/calibration_images``
tree is gitignored — run this script locally when you need the pack.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    from tqdm import tqdm as _tqdm_bar

    _HAVE_TQDM = True
except ImportError:
    _HAVE_TQDM = False
    _tqdm_bar = None  # type: ignore[misc, assignment]

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _REPO_ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

# Patch benchmark pose sampler per (camera, planar target) before each generate_target_frames call.
import benchmark_synthetic as _bs  # noqa: E402
from benchmark_synthetic import CalibCamera, TargetSpec  # noqa: E402


def _planar_outer_diag_m(spec: TargetSpec) -> float:
    """Physical diagonal of the outer corners in metres (checkerboard / dots / charuco plane)."""
    if spec.rows is None or spec.cols is None or spec.pitch_m is None:
        raise ValueError("planar spec needs rows, cols, pitch_m")
    squares_x = spec.cols + 1
    squares_y = spec.rows + 1
    w_m = squares_x * spec.pitch_m
    h_m = squares_y * spec.pitch_m
    return float(math.hypot(w_m, h_m))


def make_framing_planar_pose_sampler(
    fx: float,
    fy: float,
    width: int,
    height: int,
    board_diag_m: float,
) -> Callable[[random.Random], Tuple[np.ndarray, np.ndarray]]:
    """Sample board distance so the target is not a tiny patch for long-focal profiles.

    Uses a pinhole diagonal-size proxy: projected diagonal ~ f_eff * diag / tz. Chooses tz so
    that diagonal spans roughly ``frac`` of min(width, height), with jitter, then clamps Z.

    **Tilt vs distance:** very close boards with ±40° yaw/pitch fail visibility checks almost
    always (hundreds of expensive render attempts per frame). We pick ``tz`` first, then cap
    Euler angles tighter when ``tz`` is small so acceptance stays high.
    """
    f_eff = max(float(fx), float(fy), 1.0)
    pix_short = float(max(min(width, height), 1))

    def sample(rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
        # Slightly conservative fraction → a bit farther → fewer clipped corners.
        frac = rng.uniform(0.28, 0.48)
        z_nom = (f_eff * board_diag_m) / (frac * pix_short + 1e-9)
        z_j = z_nom * rng.uniform(0.90, 1.08)
        # Floor was too aggressive (0.24 m): with wide tilts most poses were rejected.
        tz = float(np.clip(z_j, 0.45, 1.28))
        if tz >= 0.62:
            max_deg = 40.0
        elif tz >= 0.52:
            max_deg = 32.0
        else:
            max_deg = 24.0
        rx = math.radians(rng.uniform(-max_deg, max_deg))
        ry = math.radians(rng.uniform(-max_deg, max_deg))
        rz = math.radians(rng.uniform(-max_deg, max_deg))
        # Lateral offset scales with distance so large tilts stay in frame more often.
        span = 0.10 + 0.26 * (tz / 0.70)
        span = min(span, 0.28)
        tx = rng.uniform(-span, span)
        ty = rng.uniform(-span * 0.88, span * 0.88)
        return _bs.rvec_from_euler(rx, ry, rz), np.array(
            [[tx], [ty], [tz]], dtype=np.float64
        )

    return sample


class _FallbackTqdm:
    """Minimal tqdm-like bar when ``tqdm`` is not installed."""

    def __init__(
        self,
        *,
        total: int,
        desc: str = "",
        unit: str = "",
        disable: bool = False,
        file=None,
        **_: Any,
    ) -> None:
        self.total = max(int(total), 0)
        self.desc = desc
        self.unit = unit
        self.disable = bool(disable) or self.total == 0
        self.file = file or sys.stderr
        self.n = 0
        self._postfix = ""

    def __enter__(self) -> "_FallbackTqdm":
        return self

    def __exit__(self, *args: Any) -> None:
        if self.disable:
            return
        if self.total:
            self.file.write("\n")
            self.file.flush()

    def _render(self) -> None:
        if self.disable:
            return
        pct = 100.0 * min(self.n, self.total) / self.total if self.total else 0.0
        bar_w = 32
        filled = min(bar_w, int(bar_w * self.n / self.total)) if self.total else 0
        rem = bar_w - filled
        bar = "=" * filled + (">" if rem > 0 else "") + "." * max(rem - 1, 0)
        extra = f" {self._postfix}" if self._postfix else ""
        self.file.write(
            f"\r{self.desc} |{bar}| {self.n}/{self.total} ({pct:.0f}%){extra} "
        )
        self.file.flush()

    def update(self, n: int = 1) -> None:
        if self.disable:
            return
        self.n += n
        self._render()

    def set_postfix_str(self, s: str = "", *, refresh: bool = True) -> None:
        self._postfix = s
        if self.disable:
            return
        if refresh:
            self._render()

    @staticmethod
    def write(msg: str, file=None) -> None:
        f = file or sys.stderr
        f.write(msg + "\n")
        f.flush()


def _progress_bar(
    *,
    total: int,
    desc: str,
    unit: str,
    disable: bool,
    tqdm_position: Optional[int] = None,
    leave: bool = True,
):
    if disable:
        return _FallbackTqdm(total=total, desc=desc, unit=unit, disable=True)
    if _HAVE_TQDM and _tqdm_bar is not None:
        kw: Dict[str, Any] = {
            "total": total,
            "desc": desc,
            "unit": unit,
            "disable": False,
            "smoothing": 0.05,
            "file": sys.stderr,
            "leave": leave,
            "dynamic_ncols": True,
        }
        if tqdm_position is not None:
            kw["position"] = tqdm_position
        return _tqdm_bar(**kw)
    return _FallbackTqdm(total=total, desc=desc, unit=unit, disable=False)


def _progress_write(msg: str) -> None:
    if _HAVE_TQDM:
        try:
            from tqdm import tqdm

            tqdm.write(msg)
            return
        except ImportError:
            pass
    print(msg, file=sys.stderr)


_spec = importlib.util.spec_from_file_location(
    "generate_radial_poly_synthetic_dataset",
    _SCRIPTS / "generate_radial_poly_synthetic_dataset.py",
)
if _spec is None or _spec.loader is None:
    raise RuntimeError("Could not load generate_radial_poly_synthetic_dataset.py")
_gr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gr)

generate_target_frames = _gr.generate_target_frames
DOE_LAMBDA_UM = _gr.DOE_LAMBDA_UM
DOE_PERIOD_X_UM = _gr.DOE_PERIOD_X_UM
DOE_PERIOD_Y_UM = _gr.DOE_PERIOD_Y_UM


_TARGET_SEED_SALT = {"checkerboard": 11, "circular": 29, "charuco": 47, "doe": 67}


def _default_target_specs() -> Dict[str, TargetSpec]:
    return {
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


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _row_to_camera_dict(row: Dict[str, str]) -> Dict[str, Any]:
    def f(key: str) -> float:
        return float(row[key])

    def i(key: str) -> int:
        return int(float(row[key]))

    return {
        "camera_index": i("camera_index"),
        "image_width_pixels": i("image_width_pixels"),
        "image_height_pixels": i("image_height_pixels"),
        "focal_length_x_pixels": f("focal_length_x_pixels"),
        "focal_length_y_pixels": f("focal_length_y_pixels"),
        "principal_point_x_pixels": f("principal_point_x_pixels"),
        "principal_point_y_pixels": f("principal_point_y_pixels"),
        "skew_pixels": f("skew_pixels"),
        "radial_poly_forward_a1": f("radial_poly_forward_a1"),
        "radial_poly_forward_a2": f("radial_poly_forward_a2"),
        "radial_poly_forward_a3": f("radial_poly_forward_a3"),
        "radial_poly_forward_a4": f("radial_poly_forward_a4"),
        "radial_poly_forward_a5": f("radial_poly_forward_a5"),
        "field_of_view_stratum_index": i("field_of_view_stratum_index"),
        "intrinsic_variation_profile_id": i("intrinsic_variation_profile_id"),
        "approx_horizontal_fov_deg_thin_lens": f("approx_horizontal_fov_deg_thin_lens"),
        "aspect_ratio_width_over_height": f("aspect_ratio_width_over_height"),
        "focal_length_ratio_y_over_x": f("focal_length_ratio_y_over_x"),
        "profile_label": row.get("profile_label", ""),
    }


def _make_camera_from_row(row: Dict[str, str]) -> CalibCamera:
    d = _row_to_camera_dict(row)
    fwd = [
        d["radial_poly_forward_a1"],
        d["radial_poly_forward_a2"],
        d["radial_poly_forward_a3"],
        d["radial_poly_forward_a4"],
        d["radial_poly_forward_a5"],
    ]
    return CalibCamera(
        model_id="radial_poly_cam",
        fx=d["focal_length_x_pixels"],
        fy=d["focal_length_y_pixels"],
        cx=d["principal_point_x_pixels"],
        cy=d["principal_point_y_pixels"],
        skew=d["skew_pixels"],
        fwd_coeffs=fwd,
        bwd_coeffs=[],
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--gt-csv",
        type=Path,
        default=_REPO_ROOT
        / "tests/test_images/synthetic/radial_poly_gt_intrinsics_100.csv",
        help="Ground-truth intrinsics CSV (industry column names).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=_REPO_ROOT / "tests/test_images/synthetic/calibration_images",
        help="Output root directory.",
    )
    p.add_argument(
        "--targets",
        type=str,
        default="checkerboard,circular,charuco,doe",
        help="Comma-separated target ids.",
    )
    p.add_argument(
        "--frames-per-target",
        type=int,
        default=30,
        help="Frames per camera for planar targets (checkerboard, circular, charuco).",
    )
    p.add_argument(
        "--frames-per-doe",
        type=int,
        default=1,
        help="Frames per camera for DoE only (pattern is translation-invariant; default 1).",
    )
    p.add_argument("--seed", type=int, default=20260321, help="Base RNG seed.")
    p.add_argument(
        "--camera-indices",
        type=str,
        default="",
        help='Optional subset: "0,1,5" or ranges "0-9". Empty = all rows in CSV.',
    )
    p.add_argument(
        "--no-realism", action="store_true", help="Skip noise/vignetting on images."
    )
    p.add_argument(
        "--charuco-marker-size",
        type=float,
        default=0.0175,
        metavar="M",
        help="ChArUco marker size (m).",
    )
    p.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the progress bar (plain log lines only).",
    )
    return p.parse_args()


def _parse_indices(spec: str, max_index: int) -> Optional[List[int]]:
    if not spec.strip():
        return None
    out_set: set = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a.strip()), int(b.strip())
            for k in range(lo, hi + 1):
                out_set.add(k)
        else:
            out_set.add(int(part))
    return sorted(k for k in out_set if 0 <= k <= max_index)


def _frames_for_target(target_id: str, args: argparse.Namespace) -> int:
    if target_id == "doe":
        return max(1, int(args.frames_per_doe))
    return max(1, int(args.frames_per_target))


def main() -> None:
    args = parse_args()
    gt_csv = args.gt_csv.resolve()
    if not gt_csv.is_file():
        raise SystemExit(f"GT CSV not found: {gt_csv}")

    rows = _read_csv_rows(gt_csv)
    if not rows:
        raise SystemExit("CSV has no data rows")

    want_targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    specs = _default_target_specs()
    for t in want_targets:
        if t not in specs:
            raise SystemExit(f"Unknown target '{t}'. Choose from {list(specs.keys())}")

    max_idx = max(int(float(r["camera_index"])) for r in rows)
    idx_filter = _parse_indices(args.camera_indices, max_idx)

    work_rows: List[Dict[str, str]] = []
    for row in rows:
        cam_idx = int(float(row["camera_index"]))
        if idx_filter is not None and cam_idx not in idx_filter:
            continue
        work_rows.append(row)

    planar_targets = [t for t in want_targets if t != "doe"]
    has_doe = "doe" in want_targets
    # Outer bar: one tick per planar (camera×target) plus **one** tick for all DoE (translation-invariant).
    total_tasks = len(work_rows) * len(planar_targets) + (1 if has_doe else 0)
    use_progress = not args.no_progress and total_tasks > 0 and sys.stderr.isatty()
    # Nested bars need real tqdm; fallback outer bar only otherwise.
    nested_frames_bar = use_progress and _HAVE_TQDM and _tqdm_bar is not None

    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Any] = {
        "version": 2,
        "generator": "generate_calibration_images_from_gt_csv.py",
        "gt_csv": (
            str(gt_csv.relative_to(_REPO_ROOT))
            if _REPO_ROOT in gt_csv.parents
            else str(gt_csv)
        ),
        "frames_per_target": args.frames_per_target,
        "frames_per_doe": args.frames_per_doe,
        "targets": want_targets,
        "realism": not args.no_realism,
        "cameras": [],
    }

    total = 0
    pbar_cm = _progress_bar(
        total=total_tasks,
        desc="Cameras×targets",
        unit="target",
        disable=not use_progress,
        tqdm_position=0 if nested_frames_bar else None,
        leave=True,
    )

    # (cam_entry, camera, cam_dir, w, h, cam_idx) for cameras that built OK — DoE pass fills targets["doe"].
    doe_jobs: List[Tuple[Dict[str, Any], CalibCamera, Path, int, int, int]] = []
    manifest_cameras: List[Dict[str, Any]] = []

    with pbar_cm as pbar:
        for row in work_rows:
            cam_idx = int(float(row["camera_index"]))

            cam_dir = out_root / f"camera_{cam_idx:03d}"
            cam_dir.mkdir(parents=True, exist_ok=True)
            d = _row_to_camera_dict(row)
            w, h = d["image_width_pixels"], d["image_height_pixels"]

            try:
                camera = _make_camera_from_row(row)
            except Exception as ex:
                msg = f"[skip] camera_{cam_idx:03d}: failed to build CalibCamera: {ex}"
                if use_progress:
                    pbar.update(len(planar_targets))
                    _progress_write(msg)
                else:
                    print(msg, file=sys.stderr)
                continue

            (cam_dir / "camera_gt.json").write_text(
                json.dumps(d, indent=2), encoding="utf-8"
            )

            doe_yaml = (
                "%YAML:1.0\n"
                "---\n"
                "# Auto-generated; use: --target doe --target-config <this file>\n"
                "doe:\n"
                f"  lambda_um: {DOE_LAMBDA_UM}\n"
                f"  period_x_um: {DOE_PERIOD_X_UM}\n"
                f"  period_y_um: {DOE_PERIOD_Y_UM}\n"
            )
            (cam_dir / "doe_target_config.yaml").write_text(doe_yaml, encoding="utf-8")

            cam_entry: Dict[str, Any] = {
                "camera_index": cam_idx,
                "directory": cam_dir.name,
                "image_width_pixels": w,
                "image_height_pixels": h,
                "targets": {},
            }

            for tid in planar_targets:
                spec = specs[tid]
                salt = _TARGET_SEED_SALT.get(tid, 83)
                rng = random.Random(args.seed + cam_idx * 10_007 + salt)
                diag_m = _planar_outer_diag_m(spec)
                _bs.sample_pose = make_framing_planar_pose_sampler(
                    camera.fx, camera.fy, w, h, diag_m
                )
                sub = cam_dir / tid
                n_frames = _frames_for_target(tid, args)
                inner_ctx = (
                    _tqdm_bar(
                        total=n_frames,
                        desc="  Frames",
                        unit="img",
                        position=1,
                        leave=False,
                        file=sys.stderr,
                        dynamic_ncols=True,
                    )
                    if nested_frames_bar
                    else nullcontext()
                )
                with inner_ctx as frame_pbar:
                    n = generate_target_frames(
                        sub,
                        tid,
                        spec,
                        camera,
                        w,
                        h,
                        n_frames,
                        rng,
                        realism=not args.no_realism,
                        jpeg_quality=None,
                        charuco_marker_m=args.charuco_marker_size,
                        frame_progress=frame_pbar if nested_frames_bar else None,
                    )
                rel_img = sub / "images"
                cam_entry["targets"][tid] = {
                    "frames_requested": n_frames,
                    "frames_written": n,
                    "images_dir": str(rel_img.relative_to(out_root)),
                }
                total += n
                if use_progress:
                    if nested_frames_bar:
                        pbar.set_postfix_str(f"cam {cam_idx:03d} {tid}", refresh=False)
                    else:
                        pbar.set_postfix_str(
                            f"cam {cam_idx:03d} {tid} {n}/{n_frames}f", refresh=False
                        )
                    pbar.update(1)
                else:
                    print(
                        f"camera_{cam_idx:03d}  {tid:14s}  {n}/{n_frames} frames",
                        file=sys.stderr,
                    )

            manifest_cameras.append(cam_entry)
            if has_doe:
                doe_jobs.append((cam_entry, camera, cam_dir, w, h, cam_idx))

        if has_doe:
            n_doe = _frames_for_target("doe", args)
            if doe_jobs:
                total_doe_imgs = len(doe_jobs) * n_doe
                inner_doe = (
                    _tqdm_bar(
                        total=total_doe_imgs,
                        desc="  DoE frames",
                        unit="img",
                        position=1,
                        leave=False,
                        file=sys.stderr,
                        dynamic_ncols=True,
                    )
                    if nested_frames_bar
                    else nullcontext()
                )
                with inner_doe as frame_pbar:
                    for cam_entry, camera, cam_dir, w, h, cam_idx in doe_jobs:
                        tid = "doe"
                        spec = specs[tid]
                        salt = _TARGET_SEED_SALT.get(tid, 83)
                        rng = random.Random(args.seed + cam_idx * 10_007 + salt)
                        sub = cam_dir / tid
                        n = generate_target_frames(
                            sub,
                            tid,
                            spec,
                            camera,
                            w,
                            h,
                            n_doe,
                            rng,
                            realism=not args.no_realism,
                            jpeg_quality=None,
                            charuco_marker_m=args.charuco_marker_size,
                            frame_progress=frame_pbar if nested_frames_bar else None,
                        )
                        rel_img = sub / "images"
                        cam_entry["targets"][tid] = {
                            "frames_requested": n_doe,
                            "frames_written": n,
                            "images_dir": str(rel_img.relative_to(out_root)),
                        }
                        total += n
                        if not use_progress:
                            print(
                                f"camera_{cam_idx:03d}  {tid:14s}  {n}/{n_doe} frames",
                                file=sys.stderr,
                            )
            if use_progress:
                pbar.set_postfix_str(f"DoE ({len(doe_jobs)} cams)", refresh=False)
                pbar.update(1)

        manifest["cameras"] = manifest_cameras

    (out_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Done. Wrote {total} images under {out_root}")
    print(f"Manifest: {out_root / 'manifest.json'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Evaluate intrinsic recovery vs synthetic pack ground truth (``camera_gt.json``).

For each selected camera and target with PNGs, runs ``CalibCore`` in **single** mode for
each camera model, parses ``outputs/calibration_result.json``, and compares **linear
intrinsics** (fx, fy, cx, cy, skew) to GT from the CSV-backed JSON.

For ``radial_poly_cam`` only, also reports an L2 mismatch vs GT forward polynomial
coefficients (a1…a5), when lengths allow padding. Other models use different distortion
parameterizations — treat ``fwd_dist_l2_vs_gt_radial_poly`` as informational / NaN.

Example (first camera only, default)::

    export CALIB_RENDER_SO=...   # not needed for eval (only for image generation)
    ./build/default/CalibCore --help
    python scripts/synthetic_gt_recovery_eval.py \\
      --calib-app ./build/default/CalibCore \\
      --camera-indices 0

Outputs a CSV (default under ``outputs/synthetic_gt_recovery/``), rich console text, and
optional PNG heatmaps (needs ``matplotlib``; ``uv run --extra viz`` or ``pip install matplotlib``).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

# Keep aligned with ``src/core/ModuleFactory.cpp`` ``availableCameraModelIds``.
DEFAULT_CAMERA_MODELS: List[str] = [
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

# Match ``run_compare_all_sweep.py`` / image generator.
TARGET_APP_ARGS: Dict[str, Tuple[List[str], Optional[str]]] = {
    "checkerboard": (
        ["--rows", "6", "--cols", "9", "--square-size", "0.025"],
        None,
    ),
    "circular": (
        ["--rows", "7", "--cols", "7", "--square-size", "0.02"],
        None,
    ),
    "charuco": (
        ["--rows", "6", "--cols", "9", "--square-size", "0.025"],
        None,
    ),
    "doe": (
        [],
        "doe_target_config.yaml",
    ),
}


def _load_gt(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _gt_intrinsics_linear(gt: Dict[str, Any]) -> Dict[str, float]:
    return {
        "fx": float(gt["focal_length_x_pixels"]),
        "fy": float(gt["focal_length_y_pixels"]),
        "cx": float(gt["principal_point_x_pixels"]),
        "cy": float(gt["principal_point_y_pixels"]),
        "skew": float(gt["skew_pixels"]),
    }


def _gt_radial_poly_fwd(gt: Dict[str, Any]) -> List[float]:
    return [
        float(gt["radial_poly_forward_a1"]),
        float(gt["radial_poly_forward_a2"]),
        float(gt["radial_poly_forward_a3"]),
        float(gt["radial_poly_forward_a4"]),
        float(gt["radial_poly_forward_a5"]),
    ]


def _parse_calib_result(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    intr = data.get("intrinsics") or {}
    qual = data.get("quality") or {}
    fwd = data.get("forwardDistortion")
    if not isinstance(fwd, list):
        fwd = []
    fwd_list = [float(x) for x in fwd]
    return {
        "converged": bool(data.get("converged", False)),
        "fx": float(intr.get("fx", math.nan)),
        "fy": float(intr.get("fy", math.nan)),
        "cx": float(intr.get("cx", math.nan)),
        "cy": float(intr.get("cy", math.nan)),
        "skew": float(intr.get("skew", math.nan)),
        "forward_coeffs": fwd_list,
        "rms": float(qual.get("rmsReprojectionError", math.nan)),
        "max_err": float(qual.get("maxReprojectionError", math.nan)),
        "solver_summary": str(data.get("solverSummary", ""))[:200],
    }


def _linear_errors(est: Dict[str, float], gt: Dict[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in ("fx", "fy", "cx", "cy", "skew"):
        e = est[k]
        g = gt[k]
        out[f"{k}_abs_err"] = abs(e - g) if not math.isnan(e) else math.nan
        if k in ("fx", "fy") and abs(g) > 1e-9:
            out[f"{k}_rel_err_pct"] = abs(e - g) / abs(g) * 100.0
        else:
            out[f"{k}_rel_err_pct"] = math.nan
    return out


def _radial_poly_l2(est_coeffs: List[float], gt_coeffs: List[float]) -> float:
    if not est_coeffs:
        return math.nan
    n = max(len(est_coeffs), len(gt_coeffs))
    e = list(est_coeffs) + [0.0] * (n - len(est_coeffs))
    g = list(gt_coeffs) + [0.0] * (n - len(gt_coeffs))
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(e, g)))


def _unique_order(rows: List[Dict[str, Any]], key: str) -> List[Any]:
    seen: set = set()
    out: List[Any] = []
    for r in rows:
        v = r[key]
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _k_mean_rel_pct(r: Dict[str, Any]) -> float:
    fx = r.get("fx_rel_err_pct")
    fy = r.get("fy_rel_err_pct")
    if fx is None or fy is None or (isinstance(fx, float) and math.isnan(fx)):
        return math.nan
    if isinstance(fy, float) and math.isnan(fy):
        return math.nan
    return (float(fx) + float(fy)) / 2.0


def _print_console_report(rows: List[Dict[str, Any]]) -> None:
    cameras = sorted({int(r["camera_index"]) for r in rows})
    targets = _unique_order(rows, "target")
    models = _unique_order(rows, "model")
    n_ok = sum(1 for r in rows if r.get("converged"))
    n_tot = len(rows)

    line = "=" * 88
    print(line)
    print("  Synthetic intrinsics vs ground truth (camera_gt.json)")
    print(line)
    print(f"  Cameras: {cameras}   Runs: {n_tot}   Converged: {n_ok}/{n_tot}")
    print()

    for cam in cameras:
        sub = [r for r in rows if int(r["camera_index"]) == cam]
        print(f"--- Camera {cam} ---")
        for tid in targets:
            trows = [r for r in sub if r["target"] == tid]
            if not trows:
                continue
            conv = [r for r in trows if r.get("converged")]
            fail = len(trows) - len(conv)
            print(
                f"  [{tid}]  converged {len(conv)}/{len(trows)}  (failed/non-conv: {fail})"
            )
            if conv:
                best = min(
                    conv, key=lambda r: (_k_mean_rel_pct(r), r.get("rms_px", 9e9))
                )
                km = _k_mean_rel_pct(best)
                print(
                    f"      best K (mean fx/fy rel err): {best['model']!r}  "
                    f"mean={km:.2f}%  rms={best.get('rms_px', float('nan')):.3f}px  "
                    f"max={best.get('max_err_px', float('nan')):.2f}px"
                )
                if best["model"] == "radial_poly_cam":
                    l2 = best.get("fwd_dist_l2_vs_gt_radial_poly")
                    if (
                        l2 is not None
                        and isinstance(l2, (int, float))
                        and not math.isnan(float(l2))
                    ):
                        print(
                            f"      radial_poly forward-coeff L2 vs GT: {float(l2):.6f}"
                        )
            print()

    print("--- Full matrix (fx rel % / fy rel % / RMS px) ---")
    hdr = (
        f"{'target':12} {'model':22} {'conv':5} "
        f"{'fx%':>8} {'fy%':>8} {'K%':>8} {'rms':>8} {'fwdL2':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        km = _k_mean_rel_pct(r)
        l2 = r.get("fwd_dist_l2_vs_gt_radial_poly")
        l2s = (
            f"{l2:8.4f}"
            if l2 is not None and not (isinstance(l2, float) and math.isnan(l2))
            else "     nan"
        )
        print(
            f"{r['target']:12} {r['model']:22} {str(r['converged']):5} "
            f"{r['fx_rel_err_pct']:8.2f} {r['fy_rel_err_pct']:8.2f} "
            f"{km:8.2f} {r['rms_px']:8.3f} {l2s}"
        )
    print(line)
    print(
        "  K% = mean of fx and fy relative error. fwdL2 only for radial_poly_cam vs GT polynomial.\n"
        "  High K% with low RMS can still be a valid alternate distortion parameterization.\n"
        f"  Models order ({len(models)}): {', '.join(models)}\n"
        f"  Targets order ({len(targets)}): {', '.join(targets)}"
    )


def _write_plots(
    rows: List[Dict[str, Any]],
    targets: Sequence[str],
    models: Sequence[str],
    out_dir: Path,
) -> Optional[Path]:
    try:
        import numpy as np
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "[plot] matplotlib not installed — skip PNG heatmaps. "
            "Install: uv sync --extra viz  OR  pip install matplotlib",
            file=sys.stderr,
        )
        return None

    n_t, n_m = len(targets), len(models)
    fx = np.full((n_t, n_m), np.nan)
    rms = np.full((n_t, n_m), np.nan)
    for r in rows:
        if not r.get("converged"):
            continue
        try:
            ti = targets.index(r["target"])
            mi = models.index(r["model"])
        except ValueError:
            continue
        fx[ti, mi] = float(r.get("fx_rel_err_pct", math.nan))
        rms[ti, mi] = float(r.get("rms_px", math.nan))

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(max(12, 0.45 * n_m), max(4.5, 0.45 * n_t)))

    vmax_fx = float(np.nanpercentile(fx, 95)) if np.isfinite(fx).any() else 100.0
    vmax_fx = max(vmax_fx, 1.0)
    im0 = axes[0].imshow(
        fx, aspect="auto", vmin=0.0, vmax=min(vmax_fx, 200.0), cmap="magma"
    )
    axes[0].set_title("Fx relative error vs GT (%) — lower is closer K")
    axes[0].set_yticks(range(n_t))
    axes[0].set_yticklabels(targets)
    axes[0].set_xticks(range(n_m))
    axes[0].set_xticklabels(models, rotation=55, ha="right")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    vmax_r = float(np.nanpercentile(rms, 95)) if np.isfinite(rms).any() else 10.0
    vmax_r = max(vmax_r, 0.1)
    im1 = axes[1].imshow(
        rms, aspect="auto", vmin=0.0, vmax=min(vmax_r, 500.0), cmap="viridis_r"
    )
    axes[1].set_title("RMS reprojection (px) — lower is better fit to observations")
    axes[1].set_yticks(range(n_t))
    axes[1].set_yticklabels(targets)
    axes[1].set_xticks(range(n_m))
    axes[1].set_xticklabels(models, rotation=55, ha="right")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    png = out_dir / "gt_recovery_heatmaps.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return png


def _parse_indices(spec: str, max_index: int) -> List[int]:
    out: set = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            for k in range(int(a.strip()), int(b.strip()) + 1):
                out.add(k)
        else:
            out.add(int(part))
    return sorted(k for k in out if 0 <= k <= max_index)


def _run_single(
    calib_app: Path,
    work_dir: Path,
    images_dir: Path,
    target_id: str,
    camera_root: Path,
    model_id: str,
    detection_timeout_ms: int,
    max_iterations: int,
) -> Tuple[int, Dict[str, Any]]:
    extra, doe_yaml = TARGET_APP_ARGS[target_id]
    run_yaml = work_dir / "_synth_gt_run.yaml"
    if target_id == "doe":
        ypath = camera_root / (doe_yaml or "")
        tc = str(ypath.resolve()) if ypath.is_file() else ""
        body = (
            f"%YAML:1.0\n---\n"
            f"mode: single\n"
            f"paths:\n"
            f"  image_input: directory\n"
            f'  target_config: "{tc}"\n'
            f"modules:\n"
            f"  target: doe\n"
            f"  camera_model: {model_id}\n"
            f"  solver: ceres\n"
            f"  eeprom_layout: basic_v1\n"
            f"solver:\n"
            f"  max_iterations: {max_iterations}\n"
            f"pipeline:\n"
            f"  log_level: warn\n"
            f"  detection_timeout_ms: {detection_timeout_ms}\n"
        )
    else:
        rows = int(extra[1])
        cols = int(extra[3])
        sq = float(extra[5])
        body = (
            f"%YAML:1.0\n---\n"
            f"mode: single\n"
            f"paths:\n"
            f"  image_input: directory\n"
            f'  target_config: ""\n'
            f"modules:\n"
            f"  target: {target_id}\n"
            f"  camera_model: {model_id}\n"
            f"  solver: ceres\n"
            f"  eeprom_layout: basic_v1\n"
            f"target_geometry:\n"
            f"  rows: {rows}\n"
            f"  cols: {cols}\n"
            f"  square_size: {sq}\n"
            f"solver:\n"
            f"  max_iterations: {max_iterations}\n"
            f"pipeline:\n"
            f"  log_level: warn\n"
            f"  detection_timeout_ms: {detection_timeout_ms}\n"
        )
    run_yaml.write_text(body, encoding="utf-8")
    cmd: List[str] = [
        str(calib_app),
        "--config",
        str(run_yaml.resolve()),
        "--image",
        str(images_dir),
    ]

    proc = subprocess.run(
        cmd,
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        timeout=max(detection_timeout_ms / 1000.0 * 6.0, 300.0),
    )
    out_json = work_dir / "outputs" / "calibration_result.json"
    parsed = _parse_calib_result(out_json)
    parsed["exit_code"] = proc.returncode
    if proc.returncode != 0 and not parsed.get("converged"):
        tail = (proc.stderr or "")[-400:].replace("\n", " | ")
        parsed["solver_summary"] = (parsed.get("solver_summary") or "") + " | " + tail
    return proc.returncode, parsed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    p.add_argument(
        "--calib-app",
        type=Path,
        default=_REPO_ROOT / "build/default/CalibCore",
        help="Path to CalibCore binary.",
    )
    p.add_argument(
        "--pack-root",
        type=Path,
        default=_REPO_ROOT / "tests/test_images/synthetic/calibration_images",
        help="Root containing camera_XXX/ directories.",
    )
    p.add_argument(
        "--camera-indices",
        type=str,
        default="0",
        help='Cameras to evaluate, e.g. "0" or "0-2".',
    )
    p.add_argument(
        "--targets",
        type=str,
        default="checkerboard,circular,charuco,doe",
        help="Comma-separated targets; skips any with no images under the camera dir.",
    )
    p.add_argument(
        "--models",
        type=str,
        default="",
        help="Comma-separated camera model ids; default = all ModuleFactory models.",
    )
    p.add_argument("--detection-timeout-ms", type=int, default=120_000)
    p.add_argument("--max-iterations", type=int, default=500)
    p.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="CSV path (default: outputs/synthetic_gt_recovery/gt_recovery_<camera>.csv).",
    )
    p.add_argument(
        "--quiet", action="store_true", help="Do not print the summary table."
    )
    p.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip matplotlib heatmap PNG (still writes CSV).",
    )
    p.add_argument(
        "--plot-dir",
        type=Path,
        default=None,
        help="Directory for PNG heatmaps (default: same as CSV parent).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    repo = args.repo_root.resolve()
    calib_app = args.calib_app.resolve()
    pack = args.pack_root.resolve()

    if not calib_app.is_file():
        raise SystemExit(f"CalibCore not found: {calib_app}")

    want_targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    for t in want_targets:
        if t not in TARGET_APP_ARGS:
            raise SystemExit(f"Unknown target '{t}'")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models:
        models = list(DEFAULT_CAMERA_MODELS)

    cams = _parse_indices(args.camera_indices, 9999)
    if not cams:
        raise SystemExit("No camera indices")

    out_default_dir = repo / "outputs" / "synthetic_gt_recovery"
    rows: List[Dict[str, Any]] = []

    for cam_idx in cams:
        cam_dir = pack / f"camera_{cam_idx:03d}"
        gt_path = cam_dir / "camera_gt.json"
        if not gt_path.is_file():
            print(f"[skip] camera_{cam_idx:03d}: no camera_gt.json", file=sys.stderr)
            continue
        gt_raw = _load_gt(gt_path)
        gt_lin = _gt_intrinsics_linear(gt_raw)
        gt_poly = _gt_radial_poly_fwd(gt_raw)
        w = int(gt_raw.get("image_width_pixels", 0))
        h = int(gt_raw.get("image_height_pixels", 0))

        for tid in want_targets:
            img_dir = cam_dir / tid / "images"
            if not img_dir.is_dir() or not list(img_dir.glob("*.png")):
                print(f"[skip] camera_{cam_idx:03d} {tid}: no images", file=sys.stderr)
                continue

            for model_id in models:
                with tempfile.TemporaryDirectory(
                    prefix=f"gt_eval_{cam_idx}_{tid}_{model_id}_"
                ) as td:
                    work = Path(td)
                    code, pr = _run_single(
                        calib_app,
                        work,
                        img_dir.resolve(),
                        tid,
                        cam_dir,
                        model_id,
                        args.detection_timeout_ms,
                        args.max_iterations,
                    )
                est_lin = {
                    "fx": pr.get("fx", math.nan),
                    "fy": pr.get("fy", math.nan),
                    "cx": pr.get("cx", math.nan),
                    "cy": pr.get("cy", math.nan),
                    "skew": pr.get("skew", math.nan),
                }
                le = _linear_errors(est_lin, gt_lin)
                fwd_l2 = math.nan
                if model_id == "radial_poly_cam":
                    fwd_l2 = _radial_poly_l2(pr.get("forward_coeffs", []), gt_poly)

                row: Dict[str, Any] = {
                    "camera_index": cam_idx,
                    "target": tid,
                    "model": model_id,
                    "exit_code": code,
                    "converged": pr.get("converged", False),
                    "rms_px": pr.get("rms", math.nan),
                    "max_err_px": pr.get("max_err", math.nan),
                    "fx_rel_err_pct": le["fx_rel_err_pct"],
                    "fy_rel_err_pct": le["fy_rel_err_pct"],
                    "cx_abs_err_px": le["cx_abs_err"],
                    "cy_abs_err_px": le["cy_abs_err"],
                    "skew_abs_err_px": le["skew_abs_err"],
                    "fwd_dist_l2_vs_gt_radial_poly": fwd_l2,
                    "image_w": w,
                    "image_h": h,
                    "note": pr.get("solver_summary", "")[:120],
                }
                rows.append(row)

    if not rows:
        raise SystemExit("No runs produced (missing pack or images?).")

    out_csv = args.output_csv
    if out_csv is None:
        out_default_dir.mkdir(parents=True, exist_ok=True)
        out_csv = (
            out_default_dir
            / f"gt_recovery_cameras_{'_'.join(str(c) for c in cams)}.csv"
        )
    else:
        out_csv = out_csv.resolve()
        out_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    targets_order = _unique_order(rows, "target")
    models_order = _unique_order(rows, "model")

    if not args.quiet:
        print(f"\nCSV: {out_csv}  ({len(rows)} rows)\n")
        _print_console_report(rows)

    if not args.no_plots:
        plot_dir = args.plot_dir
        if plot_dir is None:
            plot_dir = out_csv.parent
        else:
            plot_dir = plot_dir.resolve()
        png = _write_plots(rows, targets_order, models_order, plot_dir)
        if png is not None and not args.quiet:
            print(f"\nHeatmap PNG: {png}")


if __name__ == "__main__":
    main()

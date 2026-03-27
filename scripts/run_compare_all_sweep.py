#!/usr/bin/env python3
"""
Run ``CalibCore --mode compare-all --debug`` for each (camera, target) under a synthetic
calibration pack (see ``generate_calibration_images_from_gt_csv.py``).

Writes:
  - ``<report-dir>/compare_all_results.csv`` — one row per run
  - ``<report-dir>/SUMMARY.md`` — human-readable failure breakdown

Each job uses an isolated working directory so ``outputs/`` artifacts do not clash.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]

TARGETS_DEFAULT = ["checkerboard", "circular", "charuco", "doe"]

# Must match ``generate_calibration_images_from_gt_csv.py`` / dataset generator.
TARGET_APP_ARGS = {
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
        "doe_target_config.yaml",  # relative to camera dir
    ),
}


def _discover_runs(
    pack_root: Path,
    want_targets: List[str],
    camera_filter: Optional[List[int]],
) -> List[Tuple[int, str, Path]]:
    """Return list of (camera_index, target_id, images_dir)."""
    runs: List[Tuple[int, str, Path]] = []
    for cam_dir in sorted(pack_root.glob("camera_*")):
        if not cam_dir.is_dir():
            continue
        m = re.match(r"camera_(\d+)$", cam_dir.name)
        if not m:
            continue
        cam_idx = int(m.group(1))
        if camera_filter is not None and cam_idx not in camera_filter:
            continue
        for tid in want_targets:
            img_dir = cam_dir / tid / "images"
            if not img_dir.is_dir():
                continue
            pngs = list(img_dir.glob("*.png"))
            if not pngs:
                continue
            runs.append((cam_idx, tid, img_dir.resolve()))
    return runs


def _parse_result_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _parse_comparison_json(
    path: Path,
) -> Tuple[int, int, Optional[str], Optional[float]]:
    """Returns (n_converged, n_total, best_model_id, best_rms)."""
    if not path.is_file():
        return 0, 0, None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return 0, 0, None, None
    models = data.get("models") or []
    n_total = len(models)
    n_ok = sum(1 for m in models if m.get("converged"))
    best_id = None
    best_rms = None
    if models:
        best_id = models[0].get("modelId")
        best_rms = models[0].get("rmsReprojectionError")
    return n_ok, n_total, best_id, best_rms


def _classify_failure(
    converged: bool,
    summary: str,
    has_comparison: bool,
    n_conv: int,
) -> str:
    if (
        "Detection quality failed" in summary
        or "detection" in summary.lower()
        and not has_comparison
    ):
        return "detection"
    if not converged and n_conv == 0 and has_comparison:
        return "solve_all_models"
    if not converged:
        return "solve_or_other"
    return "ok"


def _run_one(
    calib_app: Path,
    cam_idx: int,
    target_id: str,
    images_dir: Path,
    camera_root: Path,
    work_root: Path,
    detection_timeout_ms: int,
    max_iterations: int,
) -> Dict[str, Any]:
    extra, doe_yaml = TARGET_APP_ARGS[target_id]
    job_name = f"cam{cam_idx:03d}_{target_id}"
    work_dir = work_root / job_name
    work_dir.mkdir(parents=True, exist_ok=True)

    run_yaml = work_dir / "compare_all_run.yaml"
    if target_id == "doe":
        yaml_path = camera_root / doe_yaml
        tc = str(yaml_path.resolve()) if yaml_path.is_file() else ""
        body = (
            f"%YAML:1.0\n---\n"
            f"mode: compare-all\n"
            f"paths:\n"
            f"  image_input: directory\n"
            f'  target_config: "{tc}"\n'
            f"modules:\n"
            f"  target: doe\n"
            f"  camera_model: pinhole_radtan_dual\n"
            f"  solver: ceres\n"
            f"  eeprom_layout: basic_v1\n"
            f"solver:\n"
            f"  max_iterations: {max_iterations}\n"
            f"pipeline:\n"
            f"  log_level: warn\n"
            f"  debug: 1\n"
            f"  detection_timeout_ms: {detection_timeout_ms}\n"
        )
    else:
        rows = int(extra[1])
        cols = int(extra[3])
        sq = float(extra[5])
        body = (
            f"%YAML:1.0\n---\n"
            f"mode: compare-all\n"
            f"paths:\n"
            f"  image_input: directory\n"
            f'  target_config: ""\n'
            f"modules:\n"
            f"  target: {target_id}\n"
            f"  camera_model: pinhole_radtan_dual\n"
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
            f"  debug: 1\n"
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
        timeout=3600,
    )

    out_json = work_dir / "outputs" / "calibration_result.json"
    cmp_json = work_dir / "outputs" / "calibration_model_comparison.json"
    result = _parse_result_json(out_json)
    converged = bool(result.get("converged", False))
    summary = str(result.get("solverSummary", ""))
    n_conv, n_tot, best_id, best_rms = _parse_comparison_json(cmp_json)
    has_cmp = cmp_json.is_file()

    failure_stage = _classify_failure(converged, summary, has_cmp, n_conv)
    err = proc.stderr or ""
    if proc.returncode < 0:
        failure_stage = "calibration_app_aborted"
        if "timed out" in err.lower() or "timeout" in err.lower():
            failure_stage = "detection_timeout_or_abort"

    return {
        "camera_index": cam_idx,
        "target_id": target_id,
        "image_count": len(list(images_dir.glob("*.png"))),
        "exit_code": proc.returncode,
        "converged": converged,
        "failure_stage": failure_stage,
        "solver_summary": summary[:500],
        "best_model_id": best_id or "",
        "best_rms_reprojection": "" if best_rms is None else best_rms,
        "models_converged": n_conv,
        "models_total": n_tot,
        "work_dir": job_name,
        "stderr_tail": err[-800:].replace("\n", " | "),
    }


def _write_summary(rows: List[Dict[str, Any]], path: Path) -> None:
    fails = [r for r in rows if not r["converged"] or r["exit_code"] != 0]
    by_stage: Dict[str, List[Dict[str, Any]]] = {}
    for r in fails:
        by_stage.setdefault(r["failure_stage"], []).append(r)

    lines = [
        "# Compare-all sweep summary",
        "",
        f"- Total jobs: **{len(rows)}**",
        f"- Succeeded (`converged` and exit 0): **{sum(1 for r in rows if r['converged'] and r['exit_code'] == 0)}**",
        f"- Failed or non-zero exit: **{len(fails)}**",
        "",
    ]

    if by_stage:
        lines.append("## Failures by stage\n")
        for stage, lst in sorted(by_stage.items(), key=lambda x: -len(x[1])):
            lines.append(f"### `{stage}` ({len(lst)} jobs)\n")
            lines.append("| Camera | Target | Exit | Summary (truncated) |")
            lines.append("|---:|---|---:|---|")
            for r in sorted(lst, key=lambda x: (x["camera_index"], x["target_id"]))[
                :80
            ]:
                summ = (
                    (r["solver_summary"] or "")
                    .replace("|", "\\|")
                    .replace("\n", " ")[:120]
                )
                lines.append(
                    f"| {r['camera_index']} | {r['target_id']} | {r['exit_code']} | {summ} |"
                )
            if len(lst) > 80:
                lines.append(f"| … | … | … | *{len(lst) - 80} more* |")
            lines.append("")

    lines.append("## Full result table\n")
    lines.append(
        "See `compare_all_results.csv` for all columns including `best_model_id`, RMS, and model counts.\n"
    )

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--pack-root",
        type=Path,
        default=_REPO_ROOT / "tests/test_images/synthetic/calibration_images",
        help="Root from generate_calibration_images_from_gt_csv.py",
    )
    ap.add_argument(
        "--report-dir",
        type=Path,
        default=_REPO_ROOT / "outputs/compare_all_sweep",
        help="Where to write CSV, SUMMARY.md, and per-job work dirs.",
    )
    ap.add_argument(
        "--calib-app",
        type=Path,
        default=_REPO_ROOT / "build/default/CalibCore",
    )
    ap.add_argument("--targets", type=str, default=",".join(TARGETS_DEFAULT))
    ap.add_argument(
        "--camera-indices",
        type=str,
        default="",
        help='Optional "0,1,2" or "0-5". Empty = all cameras in pack.',
    )
    ap.add_argument(
        "--workers", type=int, default=2, help="Parallel jobs (subprocess)."
    )
    ap.add_argument(
        "--detection-timeout-ms",
        type=int,
        default=120000,
        help="Per-frame detection budget (default 120000; built-in default 5000 is too low for 4K).",
    )
    ap.add_argument("--max-iterations", type=int, default=500)
    args = ap.parse_args()

    calib_app = args.calib_app.resolve()
    if not calib_app.is_file():
        sys.exit(f"CalibCore not found: {calib_app} (build with cmake)")

    pack_root = args.pack_root.resolve()
    if not pack_root.is_dir():
        sys.exit(f"Pack root not found: {pack_root}")

    want = [t.strip() for t in args.targets.split(",") if t.strip()]
    for t in want:
        if t not in TARGET_APP_ARGS:
            sys.exit(f"Unknown target {t}")

    cam_filter: Optional[List[int]] = None
    if args.camera_indices.strip():
        cam_filter = []
        for part in args.camera_indices.split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-", 1)
                cam_filter.extend(range(int(a), int(b) + 1))
            else:
                cam_filter.append(int(part))
        cam_filter = sorted(set(cam_filter))

    runs = _discover_runs(pack_root, want, cam_filter)
    if not runs:
        sys.exit("No (camera, target, images) runs found — generate the pack first.")

    report_dir = args.report_dir.resolve()
    work_root = report_dir / "work"
    work_root.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []

    def job(item: Tuple[int, str, Path]) -> Dict[str, Any]:
        cam_idx, tid, img_dir = item
        cam_root = pack_root / f"camera_{cam_idx:03d}"
        return _run_one(
            calib_app,
            cam_idx,
            tid,
            img_dir,
            cam_root,
            work_root,
            args.detection_timeout_ms,
            args.max_iterations,
        )

    if args.workers <= 1:
        for item in runs:
            rows.append(job(item))
            print(
                f"done cam{item[0]:03d} {item[1]} exit={rows[-1]['exit_code']} conv={rows[-1]['converged']}",
                flush=True,
            )
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(job, item): item for item in runs}
            for fut in as_completed(futs):
                item = futs[fut]
                r = fut.result()
                rows.append(r)
                print(
                    f"done cam{item[0]:03d} {item[1]} exit={r['exit_code']} conv={r['converged']}",
                    flush=True,
                )

    rows.sort(key=lambda r: (r["camera_index"], r["target_id"]))
    csv_path = report_dir / "compare_all_results.csv"
    fields = [
        "camera_index",
        "target_id",
        "image_count",
        "exit_code",
        "converged",
        "failure_stage",
        "best_model_id",
        "best_rms_reprojection",
        "models_converged",
        "models_total",
        "solver_summary",
        "work_dir",
        "stderr_tail",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    _write_summary(rows, report_dir / "SUMMARY.md")
    print(f"\nWrote {csv_path}")
    print(f"Wrote {report_dir / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()

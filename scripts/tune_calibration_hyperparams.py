#!/usr/bin/env python3
"""
Hyperparameter search for ``CalibCore`` using Optuna.

Optimizes **solver** settings plus optional **detection / frame-quality / checkerboard**
pipeline flags by minimizing a scalar reprojection metric. Each trial writes an OpenCV-style
**run YAML** (nested ``modules`` / ``target_geometry`` / ``solver`` / ``pipeline``) and runs
``CalibCore --config <that file> --image <folder>`` instead of a long argv list. Core pipeline
defaults (timeout, parallelism, workers) stay fixed unless you override
them with ``frozen_hyperparams`` or customize ``search_space``.

**Multi-camera flow (built-in):** for each Optuna trial the script **sequentially** runs
``CalibCore`` once per camera folder, reads each ``outputs/calibration_result.json``,
then combines per-camera RMS values into one objective (``mean``, ``max``, or ``blend``
via ``--objective``). You do not run the script N times—one invocation loops over all
folders and optimizes the **overall** error.

**Install (Optuna + YAML):**

  uv pip install optuna pyyaml
  # or: pip install optuna pyyaml

**Dataset file (YAML or JSON)** describes fixed calibration context and cameras::

    target: checkerboard
    camera_model: pinhole_radtan_dual
    solver: ceres
    eeprom_layout: basic_v1
    rows: 6
    cols: 9
    square_size: 0.025
    # target_config: optional/path.yaml   # per-detector OpenCV YAML

    cameras:
      - name: cam0
        images_dir: /abs/path/to/cam0/images
      - name: cam1
        images_dir: /abs/path/to/cam1/images

**Search space** (optional block ``search_space`` in the same file) defines what
Optuna tunes. Omitted keys use built-in defaults (see ``scripts/ceres_optuna_defaults.py``;
the tuner defaults to ``--ceres-search safe``).

**Examples:**

  # Folders from experiment YAML (``cameras:`` list)
  python scripts/tune_calibration_hyperparams.py \\
    --calib-app ./build/default/CalibCore \\
    --experiment scripts/tune_calibration_example.yaml \\
    --trials 40

  # Same, but pass image dirs on the command line (order = cam0, cam1, …; overrides YAML cameras)
  python scripts/tune_calibration_hyperparams.py \\
    --experiment scripts/tune_calibration_example.yaml \\
    --camera-images-dir /data/camA/images \\
    --camera-images-dir /data/camB/images \\
    --trials 40

  # No YAML: defaults + repeated ``--camera-images-dir``
  python scripts/tune_calibration_hyperparams.py \\
    --camera-images-dir ./session/cam0 \\
    --camera-images-dir ./session/cam1 \\
    --target checkerboard --trials 20

Objectives (see ``--objective``): mean RMS, max RMS across cameras, or a blend.
Failed runs (missing JSON, non-convergence penalty) map to a large loss.

**What is optimized vs fixed (default)**

* **Physically grounded (never optimized here):** ``rows``, ``cols``, ``square_size``,
  board geometry in ``target_config``, etc.
* **Default Optuna space — written under ``solver:`` in the trial YAML:** ``max_iterations``,
  ``robust_loss``, ``robust_loss_scale``, ``min_focal``, ``max_focal``, ``max_abs_skew``,
  ``max_abs_distortion``, ``no_outlier_rejection`` (maps to ``outlier_rejection``), plus
  Ceres keys ``ceres_*`` matching ``CalibrationRunConfig``. Outlier percentile / floor are
  C++ defaults unless you add them to ``frozen_hyperparams`` and extend the writer.
* **Pipeline (fixed per trial unless you tune):** ``detection_timeout_ms``,
  ``parallel_detections``, ``detect_workers`` match
  ``makeDefaultCalibrationRunConfig``. Override via ``frozen_hyperparams`` or ``search_space``.
* **Default Optuna — frame quality + checkerboard (under ``pipeline:``):** same parameter
  names as in the experiment search space; emitted as ``pipeline.frame_quality`` and
  ``pipeline.checkerboard``. Non-checkerboard targets ignore checkerboard gates. Freeze keys
  in the experiment file if you want solver-only studies.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import runpy
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "PyYAML is required. Install with:\n"
        "  pip install pyyaml\n"
        "  uv pip install pyyaml"
    ) from exc

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent

_CERES_OPTUNA_PATH = _SCRIPT_DIR / "ceres_optuna_defaults.py"
if not _CERES_OPTUNA_PATH.is_file():
    raise SystemExit(f"Missing Ceres Optuna defaults: {_CERES_OPTUNA_PATH}")
_CERES_OPTUNA_MOD = runpy.run_path(str(_CERES_OPTUNA_PATH))
_CERES_SAFE = _CERES_OPTUNA_MOD.get("CERES_OPTUNA_SEARCH_SPACE_SAFE")
_CERES_EXHAUSTIVE = _CERES_OPTUNA_MOD.get("CERES_OPTUNA_SEARCH_SPACE_EXHAUSTIVE")
if not isinstance(_CERES_SAFE, dict) or not _CERES_SAFE:
    raise SystemExit(f"Invalid CERES_OPTUNA_SEARCH_SPACE_SAFE in {_CERES_OPTUNA_PATH}")
if not isinstance(_CERES_EXHAUSTIVE, dict) or not _CERES_EXHAUSTIVE:
    raise SystemExit(
        f"Invalid CERES_OPTUNA_SEARCH_SPACE_EXHAUSTIVE in {_CERES_OPTUNA_PATH}"
    )

# Non-Ceres solver knobs; combined with a Ceres profile in ``build_default_search_space``.
_DEFAULT_NON_CERES_SOLVER_SPACE: Dict[str, Dict[str, Any]] = {
    "max_iterations": {"type": "int", "low": 50, "high": 2500},
    "robust_loss": {"type": "categorical", "choices": [True, False]},
    "robust_loss_scale": {"type": "float", "low": 0.01, "high": 30.0, "log": True},
    "min_focal": {"type": "float", "low": 0.5, "high": 5000.0, "log": True},
    "max_focal": {"type": "float", "low": 100.0, "high": 200_000.0, "log": True},
    "max_abs_skew": {"type": "float", "low": 1.0, "high": 400.0, "log": True},
    "max_abs_distortion": {"type": "float", "low": 0.05, "high": 5.0},
    "no_outlier_rejection": {"type": "categorical", "choices": [True, False]},
}

# Matches application frame-quality + checkerboard gates (see ``--help`` / ``CalibrationRunConfig``).
_DEFAULT_PIPELINE_TUNABLE_SPACE: Dict[str, Dict[str, Any]] = {
    "min_laplacian_variance": {"type": "float", "low": 0.0, "high": 400.0},
    "frame_min_mean_luma": {
        "type": "categorical",
        "choices": [-1.0, 5.0, 15.0, 30.0, 50.0],
    },
    "frame_max_mean_luma": {
        "type": "categorical",
        "choices": [-1.0, 220.0, 230.0, 240.0, 248.0],
    },
    "detection_clahe": {"type": "categorical", "choices": [False, True]},
    "detection_clahe_clip_limit": {"type": "float", "low": 1.0, "high": 4.0},
    "detection_clahe_tile_size": {"type": "int", "low": 4, "high": 16},
    "checkerboard_max_quad_angle_deviation_deg": {
        "type": "float",
        "low": 0.0,
        "high": 22.0,
    },
    "checkerboard_max_side_length_ratio": {"type": "float", "low": 0.0, "high": 1.45},
    "checkerboard_max_homography_rms_px": {"type": "float", "low": 0.0, "high": 6.0},
}


def build_default_search_space(ceres_search: str) -> Dict[str, Dict[str, Any]]:
    """Merge solver, pipeline tunables, and the chosen Ceres profile (``safe`` or ``exhaustive``)."""
    if ceres_search == "exhaustive":
        ceres = _CERES_EXHAUSTIVE
    elif ceres_search == "safe":
        ceres = _CERES_SAFE
    else:
        raise ValueError(f"unknown ceres_search profile: {ceres_search!r}")
    out: Dict[str, Dict[str, Any]] = {
        **_DEFAULT_NON_CERES_SOLVER_SPACE,
        **_DEFAULT_PIPELINE_TUNABLE_SPACE,
        **ceres,
    }
    return out


# Matches CalibrationRunConfig pipeline defaults; merged before each trial, then
# Optuna samples, then frozen_hyperparams (so frozen can override pipeline fields).
PIPELINE_FIXED_DEFAULTS: Dict[str, Any] = {
    "detection_timeout_ms": 5000,
    "parallel_detections": True,
    "detect_workers": 8,
}


def all_app_hyperparam_keys_for_space(
    base_default: Mapping[str, Dict[str, Any]],
) -> frozenset:
    return frozenset(base_default.keys()) | frozenset(PIPELINE_FIXED_DEFAULTS.keys())


def write_optuna_run_config_yaml(
    path: Path,
    exp: ExperimentConfig,
    hyperparams: Mapping[str, Any],
    *,
    target_config_path: Optional[str] = None,
) -> None:
    """
    Emit a ``CalibrationRunConfig``-compatible YAML for ``CalibCore --config``.

    Keys match ``src/core/CalibrationRunConfig.cpp`` nested readers (``readSolver``,
    ``readPipeline``, ``readFrameQualitySettings``, etc.). ``paths.image_input`` is
    ``directory``; pass ``--image <folder>`` for each camera folder.
    """
    fx = exp.fixed_app_args
    mode = str(fx.get("mode", "single"))

    solver: Dict[str, Any] = {
        "max_iterations": int(hyperparams["max_iterations"]),
        "robust_loss": 1 if hyperparams["robust_loss"] else 0,
        "robust_loss_scale": float(hyperparams["robust_loss_scale"]),
        "min_focal": float(hyperparams["min_focal"]),
        "max_focal": float(hyperparams["max_focal"]),
        "max_abs_skew": float(hyperparams["max_abs_skew"]),
        "max_abs_distortion": float(hyperparams["max_abs_distortion"]),
        "outlier_rejection": 0 if hyperparams["no_outlier_rejection"] else 1,
    }
    for k in sorted(hyperparams):
        if not k.startswith("ceres_"):
            continue
        v = hyperparams[k]
        if v is None or (isinstance(v, str) and v == ""):
            continue
        if isinstance(v, bool):
            solver[k] = 1 if v else 0
        elif isinstance(v, int) and not isinstance(v, bool):
            solver[k] = int(v)
        elif isinstance(v, float):
            solver[k] = float(v)
        else:
            solver[k] = v

    pipeline: Dict[str, Any] = {
        "log_level": "error",
        "debug": 0,
        "detection_timeout_ms": int(hyperparams["detection_timeout_ms"]),
        "parallel_detections": 1 if hyperparams["parallel_detections"] else 0,
        "detect_workers": int(hyperparams["detect_workers"]),
        "cache_decoded_frames": 1 if fx.get("cache_decoded_frames") else 0,
        "frame_quality": {
            "min_laplacian_variance": float(hyperparams["min_laplacian_variance"]),
            "min_mean_luma": float(hyperparams["frame_min_mean_luma"]),
            "max_mean_luma": float(hyperparams["frame_max_mean_luma"]),
            "clahe_enabled": 1 if bool(hyperparams.get("detection_clahe")) else 0,
            "clahe_clip_limit": float(hyperparams["detection_clahe_clip_limit"]),
            "clahe_tile_size": int(hyperparams["detection_clahe_tile_size"]),
        },
        "checkerboard": {
            "max_quad_angle_deviation_deg": float(
                hyperparams["checkerboard_max_quad_angle_deviation_deg"]
            ),
            "max_side_length_ratio": float(
                hyperparams["checkerboard_max_side_length_ratio"]
            ),
            "max_homography_rms_px": float(
                hyperparams["checkerboard_max_homography_rms_px"]
            ),
        },
    }
    if fx.get("decoded_frame_cache_dir"):
        pipeline["decoded_frame_cache_dir"] = str(fx["decoded_frame_cache_dir"])

    doc = {
        "config_version": 1,
        "mode": mode,
        "modules": {
            "target": exp.target,
            "camera_model": exp.camera_model,
            "solver": exp.solver,
            "eeprom_layout": exp.eeprom_layout,
        },
        "paths": {
            "image_input": "directory",
            "images_dir": "",
            "target_config": target_config_path or "",
        },
        "target_geometry": {
            "planar": {
                "rows": int(exp.rows),
                "cols": int(exp.cols),
                "square_size": float(exp.square_size),
            },
        },
        "solver": solver,
        "pipeline": pipeline,
    }

    body = yaml.dump(doc, default_flow_style=False, sort_keys=False, allow_unicode=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("%YAML:1.0\n---\n" + body, encoding="utf-8")


@dataclass
class CameraEntry:
    name: str
    images_dir: Path
    target_config: Optional[Path] = None


@dataclass
class ExperimentConfig:
    target: str
    camera_model: str
    solver: str
    eeprom_layout: str
    rows: int
    cols: int
    square_size: float
    target_config: Optional[Path]
    cameras: List[CameraEntry]
    search_space: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    fixed_app_args: Dict[str, Any] = field(default_factory=dict)
    # Hyperparameters not tuned (constant across trials); removed from search space.
    frozen_hyperparams: Dict[str, Any] = field(default_factory=dict)


def _load_experiment(path: Path) -> ExperimentConfig:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Experiment file must be a mapping: {path}")

    cams_raw = data.get("cameras")
    cameras: List[CameraEntry] = []
    if cams_raw is None:
        cams_raw = []
    if not isinstance(cams_raw, list):
        raise ValueError(
            "'cameras' must be a list (may be empty if using --camera-images-dir)"
        )
    for i, c in enumerate(cams_raw):
        if not isinstance(c, dict):
            raise ValueError(f"cameras[{i}] must be an object")
        name = str(c.get("name", f"cam{i}"))
        im = c.get("images_dir")
        if not im:
            raise ValueError(f"cameras[{i}].images_dir is required")
        images_dir = Path(im).expanduser().resolve()
        tc = c.get("target_config")
        tc_path = Path(tc).expanduser().resolve() if tc else None
        if tc_path is not None and not tc_path.is_file():
            raise FileNotFoundError(f"target_config not found: {tc_path}")
        cameras.append(
            CameraEntry(name=name, images_dir=images_dir, target_config=tc_path)
        )

    global_tc = data.get("target_config")
    g_path = Path(global_tc).expanduser().resolve() if global_tc else None
    if g_path is not None and not g_path.is_file():
        raise FileNotFoundError(f"target_config not found: {g_path}")

    ss = data.get("search_space")
    search_space: Dict[str, Dict[str, Any]] = {}
    if isinstance(ss, dict):
        search_space = {
            str(k): dict(v) if isinstance(v, dict) else {} for k, v in ss.items()
        }

    fixed = data.get("fixed_app_args")
    if fixed is None:
        fixed = data.get("fixed_cli")  # legacy alias
    fixed_app_args: Dict[str, Any] = {}
    if isinstance(fixed, dict):
        fixed_app_args = dict(fixed)

    fh = data.get("frozen_hyperparams")
    frozen_hyperparams: Dict[str, Any] = {}
    if isinstance(fh, dict):
        frozen_hyperparams = dict(fh)

    return ExperimentConfig(
        target=str(data.get("target", "checkerboard")),
        camera_model=str(data.get("camera_model", "pinhole_radtan_dual")),
        solver=str(data.get("solver", "ceres")),
        eeprom_layout=str(data.get("eeprom_layout", "basic_v1")),
        rows=int(data.get("rows", 6)),
        cols=int(data.get("cols", 9)),
        square_size=float(data.get("square_size", 0.025)),
        target_config=g_path,
        cameras=cameras,
        search_space=search_space,
        fixed_app_args=fixed_app_args,
        frozen_hyperparams=frozen_hyperparams,
    )


def default_experiment_config() -> ExperimentConfig:
    """Defaults when no ``--experiment`` YAML/JSON is given."""
    return ExperimentConfig(
        target="checkerboard",
        camera_model="pinhole_radtan_dual",
        solver="ceres",
        eeprom_layout="basic_v1",
        rows=6,
        cols=9,
        square_size=0.025,
        target_config=None,
        cameras=[],
    )


def cameras_from_image_dirs(paths: Sequence[str]) -> List[CameraEntry]:
    out: List[CameraEntry] = []
    for i, raw in enumerate(paths):
        p = Path(raw).expanduser().resolve()
        if not p.is_dir():
            raise NotADirectoryError(f"camera images dir is not a directory: {p}")
        out.append(CameraEntry(name=f"cam{i}", images_dir=p, target_config=None))
    return out


def _image_files_in_dir(images_dir: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    files: List[Path] = []
    for p in sorted(images_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    return files


def expand_doe_cameras_per_image(
    cameras: Sequence[CameraEntry], split_root: Path
) -> List[CameraEntry]:
    """Expand each camera folder into one camera entry per image (DoE translation-invariant flow)."""
    out: List[CameraEntry] = []
    split_root.mkdir(parents=True, exist_ok=True)
    for cam in cameras:
        image_files = _image_files_in_dir(cam.images_dir)
        if len(image_files) <= 1:
            out.append(cam)
            continue
        cam_root = split_root / cam.name
        cam_root.mkdir(parents=True, exist_ok=True)
        for idx, img in enumerate(image_files):
            # Keep per-image inputs stable across trials and avoid data duplication when possible.
            one_dir = cam_root / f"{idx:03d}_{img.stem}"
            one_dir.mkdir(parents=True, exist_ok=True)
            dst = one_dir / img.name
            if not dst.exists():
                try:
                    os.symlink(img, dst)
                except OSError:
                    shutil.copy2(img, dst)
            out.append(
                CameraEntry(
                    name=f"{cam.name}__{img.stem}",
                    images_dir=one_dir.resolve(),
                    target_config=cam.target_config,
                )
            )
    return out


def _merged_search_space(
    exp: ExperimentConfig, base_default_space: Mapping[str, Mapping[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    merged = {k: dict(v) for k, v in base_default_space.items()}
    for k, spec in exp.search_space.items():
        if spec:
            merged[k] = {**merged.get(k, {}), **spec}
        else:
            merged.pop(k, None)  # empty dict disables a default key
    for k in exp.frozen_hyperparams:
        merged.pop(k, None)
    return merged


def suggest_hyperparams(
    trial: Any, space: Mapping[str, Mapping[str, Any]]
) -> Dict[str, Any]:
    """Sample hyperparameters from merged search_space definitions."""
    h: Dict[str, Any] = {}
    for name, spec in space.items():
        t = spec.get("type", "float")
        if t == "float":
            low = float(spec["low"])
            high = float(spec["high"])
            log = bool(spec.get("log", False))
            h[name] = trial.suggest_float(name, low, high, log=log)
        elif t == "int":
            h[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
        elif t == "categorical":
            choices = list(spec["choices"])
            h[name] = trial.suggest_categorical(name, choices)
        else:
            raise ValueError(f"Unknown search_space type for {name}: {t}")

    # Enforce min_focal < max_focal when both tuned
    if "min_focal" in h and "max_focal" in h:
        lo = float(h["min_focal"])
        hi = float(h["max_focal"])
        if lo >= hi:
            h["min_focal"], h["max_focal"] = min(lo, hi * 0.5), max(hi, lo * 2.0)

    if (
        "ceres_min_linear_solver_iterations" in h
        and "ceres_max_linear_solver_iterations" in h
    ):
        lo_i = int(h["ceres_min_linear_solver_iterations"])
        hi_i = int(h["ceres_max_linear_solver_iterations"])
        if lo_i > hi_i:
            (
                h["ceres_min_linear_solver_iterations"],
                h["ceres_max_linear_solver_iterations"],
            ) = hi_i, lo_i
        lo_i = int(h["ceres_min_linear_solver_iterations"])
        hi_i = int(h["ceres_max_linear_solver_iterations"])
        if lo_i == hi_i:
            h["ceres_max_linear_solver_iterations"] = hi_i + 1

    return h


def build_argv(
    calib_app: Path,
    images_dir: Path,
    run_config_yaml: Path,
) -> List[str]:
    """Minimal argv: merged hyperparameters live in ``run_config_yaml`` (see ``write_optuna_run_config_yaml``)."""
    return [
        str(calib_app),
        "--config",
        str(run_config_yaml.resolve()),
        "--image",
        str(images_dir),
    ]


def run_calibration_app(
    argv: Sequence[str],
    cwd: Path,
) -> subprocess.CompletedProcess[str]:
    cwd.mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        list(argv),
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=None,
    )


def parse_result_json(json_path: Path) -> Tuple[bool, float, float]:
    if not json_path.is_file():
        return False, float("nan"), float("nan")
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False, float("nan"), float("nan")
    if not isinstance(data, dict):
        return False, float("nan"), float("nan")
    conv = bool(data.get("converged", False))
    q = data.get("quality") or {}
    if not isinstance(q, dict):
        q = {}
    try:
        rms = float(q.get("rmsReprojectionError", float("nan")))
    except (TypeError, ValueError):
        rms = float("nan")
    try:
        mx = float(q.get("maxReprojectionError", float("nan")))
    except (TypeError, ValueError):
        mx = float("nan")
    return conv, rms, mx


def objective_value(
    rms_list: List[float],
    converged_list: List[bool],
    *,
    mode: str,
    not_converged_penalty: float,
    nan_penalty: float,
) -> float:
    """Scalar loss for Optuna (lower is better)."""
    losses: List[float] = []
    for conv, rms in zip(converged_list, rms_list):
        if math.isnan(rms):
            losses.append(nan_penalty)
        elif not conv:
            losses.append(not_converged_penalty + rms)
        else:
            losses.append(rms)
    if not losses:
        return nan_penalty
    if mode == "mean":
        return float(sum(losses) / len(losses))
    if mode == "max":
        return float(max(losses))
    if mode == "blend":
        return float(0.75 * (sum(losses) / len(losses)) + 0.25 * max(losses))
    raise ValueError(f"Unknown objective mode: {mode}")


def make_objective(
    calib_app: Path,
    exp: ExperimentConfig,
    space: Mapping[str, Mapping[str, Any]],
    work_root: Path,
    objective_mode: str,
    not_converged_penalty: float,
    nan_penalty: float,
    enable_pruning: bool,
    verbose_trials: bool,
):
    import optuna

    def objective(trial: Any) -> float:
        hyperparams = dict(PIPELINE_FIXED_DEFAULTS)
        hyperparams.update(suggest_hyperparams(trial, space))
        hyperparams.update(exp.frozen_hyperparams)
        trial_dir = work_root / f"trial_{trial.number:05d}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        rms_vals: List[float] = []
        conv_vals: List[bool] = []
        cam_names: List[str] = []
        stderr_parts: List[str] = []
        return_codes: List[int] = []

        for step, cam in enumerate(exp.cameras):
            if not cam.images_dir.is_dir():
                raise FileNotFoundError(
                    f"images_dir is not a directory: {cam.images_dir}"
                )

            cam_work = trial_dir / cam.name
            cam_work.mkdir(parents=True, exist_ok=True)
            tc = cam.target_config or exp.target_config
            run_yaml = cam_work / "optuna_run_config.yaml"
            write_optuna_run_config_yaml(
                run_yaml,
                exp,
                hyperparams,
                target_config_path=str(tc.resolve()) if tc is not None else "",
            )
            if step == 0:
                trial.set_user_attr("run_config_yaml", str(run_yaml.resolve()))
            argv = build_argv(
                calib_app,
                cam.images_dir,
                run_yaml,
            )
            proc = run_calibration_app(argv, cwd=cam_work)
            return_codes.append(proc.returncode)
            if proc.stderr:
                stderr_parts.append(
                    f"=== {cam.name} (exit {proc.returncode}) ===\n{proc.stderr}"
                )
            json_path = cam_work / "outputs" / "calibration_result.json"
            conv, rms, _ = parse_result_json(json_path)
            if proc.returncode != 0 and math.isnan(rms):
                # calibration run failed and left no usable JSON
                pass

            rms_vals.append(rms)
            conv_vals.append(conv)
            cam_names.append(cam.name)

            if verbose_trials:
                agg_so_far = objective_value(
                    rms_vals,
                    conv_vals,
                    mode=objective_mode,
                    not_converged_penalty=not_converged_penalty,
                    nan_penalty=nan_penalty,
                )
                print(
                    f"[trial {trial.number}] after {cam.name}: "
                    f"rms={rms:.6f} converged={conv} "
                    f"running_{objective_mode}={agg_so_far:.6f}",
                    flush=True,
                )

            if enable_pruning and len(exp.cameras) > 1:
                intermediate = objective_value(
                    rms_vals,
                    conv_vals,
                    mode=objective_mode,
                    not_converged_penalty=not_converged_penalty,
                    nan_penalty=nan_penalty,
                )
                trial.report(intermediate, step=step)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        loss = objective_value(
            rms_vals,
            conv_vals,
            mode=objective_mode,
            not_converged_penalty=not_converged_penalty,
            nan_penalty=nan_penalty,
        )
        trial.set_user_attr("per_camera_rms", rms_vals)
        trial.set_user_attr("per_camera_converged", conv_vals)
        trial.set_user_attr("per_camera_names", cam_names)
        trial.set_user_attr("aggregate_objective", loss)
        trial.set_user_attr("calibration_app_return_codes", return_codes)
        combined_err = "\n".join(stderr_parts)
        trial.set_user_attr("stderr_tail", combined_err[-4000:] if combined_err else "")
        if verbose_trials:
            print(
                f"[trial {trial.number}] done: cameras={cam_names} "
                f"rms={rms_vals} converged={conv_vals} "
                f"objective({objective_mode})={loss:.6f}",
                flush=True,
            )
        return loss

    return objective


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.split("**Install")[0].strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--calib-app",
        type=Path,
        default=_REPO_ROOT / "build" / "default" / "CalibCore",
        help="Path to CalibCore executable.",
    )
    p.add_argument(
        "--experiment",
        type=Path,
        default=None,
        help="YAML or JSON experiment file (target, optional cameras, search_space). "
        "Optional if you pass --camera-images-dir and use target flags.",
    )
    p.add_argument(
        "--camera-images-dir",
        action="append",
        default=None,
        metavar="DIR",
        dest="camera_images_dirs",
        help="Image directory for one camera; repeat for each camera (cam0, cam1, …). "
        "If set, replaces the experiment file's cameras list.",
    )
    p.add_argument(
        "--target",
        default=None,
        help="Target detector id (when no --experiment). Default: checkerboard.",
    )
    p.add_argument(
        "--camera-model",
        default=None,
        dest="camera_model",
        help="Camera model id (when no --experiment). Default: pinhole_radtan_dual.",
    )
    p.add_argument(
        "--solver",
        default=None,
        help="Solver id (when no --experiment). Default: ceres.",
    )
    p.add_argument(
        "--eeprom-layout",
        default=None,
        dest="eeprom_layout",
        help="EEPROM layout id (when no --experiment). Default: basic_v1.",
    )
    p.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Checkerboard inner rows (no --experiment).",
    )
    p.add_argument(
        "--cols",
        type=int,
        default=None,
        help="Checkerboard inner cols (no --experiment).",
    )
    p.add_argument(
        "--square-size",
        type=float,
        default=None,
        dest="square_size",
        help="Square size in meters (no --experiment). Default: 0.025.",
    )
    p.add_argument(
        "--target-config",
        type=Path,
        default=None,
        dest="target_config",
        help="Global target-config YAML (when no --experiment).",
    )
    p.add_argument(
        "--verbose-trials",
        action="store_true",
        help="Print per-camera RMS and running aggregate objective during each trial.",
    )
    p.add_argument("--trials", type=int, default=30, help="Number of Optuna trials.")
    p.add_argument("--seed", type=int, default=0, help="Random seed.")
    p.add_argument(
        "--study-name",
        type=str,
        default="calib_hyperparams",
        help="Optuna study name (for storage backends).",
    )
    p.add_argument(
        "--storage",
        type=str,
        default=None,
        help="Optuna storage URL, e.g. sqlite:///study.db (default: in-memory).",
    )
    p.add_argument(
        "--objective",
        choices=("mean", "max", "blend"),
        default="mean",
        help="Aggregate reprojection loss over cameras (default: mean RMS).",
    )
    p.add_argument(
        "--not-converged-penalty",
        type=float,
        default=1000.0,
        help="Added to RMS when the calibration run reports converged=false.",
    )
    p.add_argument(
        "--nan-penalty",
        type=float,
        default=1.0e6,
        help="Loss when JSON is missing or RMS is NaN.",
    )
    p.add_argument(
        "--no-prune",
        action="store_true",
        help="Disable median pruning between cameras.",
    )
    p.add_argument(
        "--export-best",
        type=Path,
        default=None,
        help="Write best hyperparameters + example argv to this JSON path.",
    )
    p.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Directory for trial working copies (default: <repo>/outputs/optuna_calib_runs/<study>).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate CalibCore, experiment, search space, and camera folders; exit without Optuna.",
    )
    p.add_argument(
        "--ceres-search",
        choices=("safe", "exhaustive"),
        default="safe",
        help="Which Ceres dimensions to sample: 'safe' (default) avoids incompatible random "
        "combinations; 'exhaustive' uses the full grid in scripts/ceres_optuna_defaults.py.",
    )
    p.add_argument(
        "--no-progress-bar",
        action="store_true",
        help="Disable Optuna's tqdm trial progress bar (enabled by default).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    calib_app = args.calib_app.resolve()
    if not calib_app.is_file():
        print(f"CalibCore not found: {calib_app}", file=sys.stderr)
        return 1

    exp_path: Optional[Path] = None
    if args.experiment is not None:
        exp_path = args.experiment.resolve()
        exp = _load_experiment(exp_path)
    else:
        exp = default_experiment_config()
        if args.target is not None:
            exp.target = args.target
        if args.camera_model is not None:
            exp.camera_model = args.camera_model
        if args.solver is not None:
            exp.solver = args.solver
        if args.eeprom_layout is not None:
            exp.eeprom_layout = args.eeprom_layout
        if args.rows is not None:
            exp.rows = args.rows
        if args.cols is not None:
            exp.cols = args.cols
        if args.square_size is not None:
            exp.square_size = args.square_size
        if args.target_config is not None:
            tc = args.target_config.expanduser().resolve()
            if not tc.is_file():
                print(f"--target-config not found: {tc}", file=sys.stderr)
                return 1
            exp.target_config = tc

    image_dirs = args.camera_images_dirs
    if image_dirs:
        try:
            exp.cameras = cameras_from_image_dirs(image_dirs)
        except NotADirectoryError as ex:
            print(str(ex), file=sys.stderr)
            return 1

    if not exp.cameras:
        print(
            "No camera image folders: set ``cameras`` in the experiment YAML, or pass "
            "one or more --camera-images-dir DIR (repeat per camera).",
            file=sys.stderr,
        )
        return 1

    if exp.target == "doe":
        split_root = _REPO_ROOT / "outputs" / "optuna_doe_split_inputs"
        exp.cameras = expand_doe_cameras_per_image(exp.cameras, split_root)

    base_default_space = build_default_search_space(args.ceres_search)
    all_app_keys = all_app_hyperparam_keys_for_space(base_default_space)
    space = _merged_search_space(exp, base_default_space)

    overlap = set(exp.frozen_hyperparams) & set(space)
    if overlap:
        print(
            f"frozen_hyperparams must not overlap tuned keys. Overlap: {sorted(overlap)}",
            file=sys.stderr,
        )
        return 1
    covered_by_pipeline = set(PIPELINE_FIXED_DEFAULTS.keys())
    missing = (
        all_app_keys - set(space) - set(exp.frozen_hyperparams) - covered_by_pipeline
    )
    if missing:
        print(
            "Every tunable hyperparameter must be tuned, frozen, or covered by pipeline defaults.\n"
            f"  Missing: {sorted(missing)}\n"
            "  Use frozen_hyperparams or add the key to search_space in the experiment file.",
            file=sys.stderr,
        )
        return 1

    if args.dry_run:
        print("Dry-run OK — configuration is valid.", flush=True)
        print(f"  CalibCore: {calib_app}", flush=True)
        print(f"  ceres-search profile: {args.ceres_search}", flush=True)
        print(f"  search dimensions: {len(space)}", flush=True)
        for c in exp.cameras:
            ok = "OK" if c.images_dir.is_dir() else "MISSING"
            print(f"  camera {c.name}: {c.images_dir} ({ok})", flush=True)
        print(
            "Next: install Optuna if needed (`pip install optuna`), then run without --dry-run to "
            f"minimise quality.rmsReprojectionError ({args.objective} over cameras).",
            flush=True,
        )
        return 0

    try:
        import optuna
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "Optuna is required for tuning. Install with:\n"
            "  pip install optuna pyyaml\n"
            '  uv pip install -e ".[tune]"'
        ) from exc

    study_name = args.study_name
    work_root = args.work_dir
    if work_root is None:
        work_root = _REPO_ROOT / "outputs" / "optuna_calib_runs" / study_name
    work_root = work_root.resolve()
    work_root.mkdir(parents=True, exist_ok=True)

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner: Optional[optuna.pruners.BasePruner] = None
    if not args.no_prune and len(exp.cameras) > 1:
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0)

    study = optuna.create_study(
        study_name=study_name,
        storage=args.storage,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=bool(args.storage),
    )

    objective = make_objective(
        calib_app=calib_app,
        exp=exp,
        space=space,
        work_root=work_root,
        objective_mode=args.objective,
        not_converged_penalty=args.not_converged_penalty,
        nan_penalty=args.nan_penalty,
        enable_pruning=not args.no_prune and len(exp.cameras) > 1,
        verbose_trials=args.verbose_trials,
    )

    n_cams = len(exp.cameras)
    print(
        f"Study '{study_name}': {n_cams} camera folder(s) → each trial runs CalibCore "
        f"{n_cams} time(s); objective={args.objective} of per-camera RMS; "
        f"ceres-search={args.ceres_search}.\n",
        flush=True,
    )
    try:
        study.optimize(
            objective,
            n_trials=args.trials,
            show_progress_bar=not args.no_progress_bar,
        )
    except KeyboardInterrupt:
        print("\nInterrupted — study may be incomplete.", flush=True)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        print(
            "No completed Optuna trials (all pruned or failed). "
            "Check images, target geometry (rows/cols/square_size), and run with "
            "`--verbose-trials` to see per-camera RMS and calibration stderr.",
            file=sys.stderr,
        )
        return 1

    best = study.best_trial
    print("\n=== Best trial ===")
    print(f"  number: {best.number}")
    print(f"  value:  {best.value}")
    print(f"  params: {best.params}")
    if best.user_attrs.get("per_camera_rms") is not None:
        names = best.user_attrs.get("per_camera_names") or []
        rms_list = best.user_attrs.get("per_camera_rms") or []
        pairs = list(zip(names, rms_list)) if names else list(enumerate(rms_list))
        print(f"  per_camera: {pairs}")
        print(
            f"  aggregate ({args.objective}): {best.user_attrs.get('aggregate_objective')}"
        )

    if args.export_best:
        hp: Dict[str, Any] = dict(PIPELINE_FIXED_DEFAULTS)
        hp.update(dict(best.params))
        hp.update(exp.frozen_hyperparams)
        missing_export = all_app_keys - set(hp)
        if missing_export:
            raise RuntimeError(f"best trial missing params {sorted(missing_export)}")

        export: Dict[str, Any] = {
            "study_name": study_name,
            "ceres_search_profile": args.ceres_search,
            "best_trial": best.number,
            "best_value": best.value,
            "experiment_file": str(exp_path) if exp_path else None,
            "cameras": [
                {"name": c.name, "images_dir": str(c.images_dir)} for c in exp.cameras
            ],
            "tuned_params": dict(best.params),
            "pipeline_fixed_defaults": dict(PIPELINE_FIXED_DEFAULTS),
            "frozen_hyperparams": dict(exp.frozen_hyperparams),
            "merged_hyperparams": hp,
            "objective": args.objective,
        }
        ex0 = exp.cameras[0]
        out_path = args.export_best.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        best_run_yaml = out_path.parent / f"{out_path.stem}_run_config.yaml"
        tc0 = ex0.target_config or exp.target_config
        write_optuna_run_config_yaml(
            best_run_yaml,
            exp,
            hp,
            target_config_path=str(tc0.resolve()) if tc0 is not None else "",
        )
        argv = build_argv(
            calib_app,
            ex0.images_dir,
            best_run_yaml,
        )
        export["run_config_yaml"] = str(best_run_yaml.resolve())
        export["example_argv"] = argv
        export["example_app_command_line"] = " ".join(shlex.quote(a) for a in argv)
        out_path.write_text(json.dumps(export, indent=2), encoding="utf-8")
        print(f"Wrote best config: {out_path}")
        print(f"Wrote best run YAML (for --config): {best_run_yaml}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

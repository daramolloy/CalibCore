"""Locate the CalibCore executable."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

# Must match CMakePresets.json configurePresets binaryDir leaf names + common ad-hoc dirs.
_BUILD_PRESET_ORDER = ("release", "default", "analyze", "asan-ubsan")
_last_resolution_error: str | None = None


def _exe_filenames() -> tuple[str, ...]:
    if sys.platform == "win32":
        return ("CalibCore.exe", "CalibCore")
    return ("CalibCore",)


def _is_calibcore_repo(root: Path) -> bool:
    """Identify this repository (avoids picking up an unrelated parent CMake project)."""
    return (root / "apps" / "CalibCore" / "main.cpp").is_file()


def _repo_root_from_package() -> Path | None:
    """gui/calibcore_gui → repository root."""
    try:
        root = Path(__file__).resolve().parents[2]
    except IndexError:
        return None
    if (root / "CMakeLists.txt").is_file() and _is_calibcore_repo(root):
        return root
    return None


def _repo_root_from_cwd() -> Path | None:
    """Walk upward from cwd so `python -m calibcore_gui` works from any subfolder of the clone."""
    here = Path.cwd().resolve()
    for d in [here, *here.parents]:
        if (d / "CMakeLists.txt").is_file() and _is_calibcore_repo(d):
            return d
    return None


def _repo_roots() -> list[Path]:
    roots: list[Path] = []
    for fn in (_repo_root_from_package, _repo_root_from_cwd):
        r = fn()
        if r is not None:
            rp = r.resolve()
            if rp not in roots:
                roots.append(rp)
    return roots


def resolve_repo_root() -> Path | None:
    """First discovered CalibCore repository root, or None."""
    roots = _repo_roots()
    return roots[0] if roots else None


def _try_executable(build_dir: Path) -> Path | None:
    for name in _exe_filenames():
        p = build_dir / name
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp.is_file() and os.access(rp, os.X_OK):
            return rp
    return None


def _discover_cmake_binaries(repo_root: Path) -> list[Path]:
    """
    Scan build/<preset>/CalibCore[.exe] in a fixed order.

    Presets follow repo CMakePresets; unknown build/* subdirs are included last.
    """
    build = repo_root / "build"
    if not build.is_dir():
        return []

    found: list[Path] = []
    seen: set[Path] = set()

    # Prefer the top-level ad-hoc build dir first (common local workflow: `cmake --build build`).
    top_level = _try_executable(build)
    if top_level is not None and top_level not in seen:
        seen.add(top_level)
        found.append(top_level)

    for preset in _BUILD_PRESET_ORDER:
        exe = _try_executable(build / preset)
        if exe is not None and exe not in seen:
            seen.add(exe)
            found.append(exe)

    try:
        for sub in sorted(build.iterdir(), key=lambda p: p.name.lower()):
            if not sub.is_dir() or sub.name in _BUILD_PRESET_ORDER:
                continue
            exe = _try_executable(sub)
            if exe is not None and exe not in seen:
                seen.add(exe)
                found.append(exe)
    except OSError:
        pass

    return found


def _candidates() -> list[Path]:
    out: list[Path] = []

    env = os.environ.get("CALIBCORE_EXE", "").strip()
    if env:
        out.append(Path(env))

    for root in _repo_roots():
        out.extend(_discover_cmake_binaries(root))

    # PyInstaller: bundle dir = folder containing the one-file exe; also MEIPASS for onefile assets
    if getattr(sys, "frozen", False):
        exe = Path(sys.executable).resolve()
        for name in _exe_filenames():
            out.append(exe.parent / name)
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            mp = Path(meipass)
            for name in _exe_filenames():
                out.append(mp / name)

    # Dev: argv[0] is python or script path
    try:
        anchor = Path(sys.argv[0]).resolve()
        if anchor.is_file():
            for name in _exe_filenames():
                out.append(anchor.parent / name)
    except (OSError, ValueError):
        pass

    which = shutil.which("CalibCore")
    if which:
        out.append(Path(which))
    if sys.platform == "win32":
        which_exe = shutil.which("CalibCore.exe")
        if which_exe:
            out.append(Path(which_exe))

    return out


def resolve_calibcore_binary() -> Path | None:
    """Return path to calibration executable, or None if not found/ambiguous."""
    global _last_resolution_error
    _last_resolution_error = None
    seen: set[Path] = set()
    found: list[Path] = []
    for p in _candidates():
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp in seen:
            continue
        seen.add(rp)
        if rp.is_file() and os.access(rp, os.X_OK):
            found.append(rp)

    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        _last_resolution_error = (
            "Multiple CalibCore binaries found; "
            "please select one via Locate binary…\n"
            + "\n".join(f"- {p}" for p in found)
        )
    return None


def get_last_resolution_error() -> str | None:
    """Last binary-resolution error (if any)."""
    return _last_resolution_error

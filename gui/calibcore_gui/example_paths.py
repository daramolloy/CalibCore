"""Default paths to checked-in test fixtures (when running from a source checkout)."""

from __future__ import annotations

from pathlib import Path

from .binary_resolver import resolve_repo_root


def default_checkerboard_example() -> tuple[Path | None, Path | None]:
    """
    Example config + image folder shipped under tests/test_images/.

    Returns (run_yaml, image_dir_or_file) if both exist; otherwise (None, None).
    """
    root = resolve_repo_root()
    if root is None:
        return None, None
    cfg = root / "tests" / "test_images" / "run_checkerboard.yaml"
    images = root / "tests" / "test_images" / "Checkerboard"
    if cfg.is_file() and images.is_dir():
        return cfg.resolve(), images.resolve()
    return None, None

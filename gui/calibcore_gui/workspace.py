"""Prepare a per-run workspace directory and merged run config."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from collections.abc import Sequence
from tempfile import mkdtemp
from typing import Any

import yaml


def _load_run_yaml(path: Path) -> dict[str, Any]:
    """Load OpenCV-style YAML (may start with %YAML:1.0) for path extraction only."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    if lines and lines[0].strip().startswith("%YAML"):
        lines = lines[1:]
    text = "\n".join(lines)
    data = yaml.safe_load(text)
    return data if isinstance(data, dict) else {}


def _patch_pipeline_debug_line(text: str, debug: bool) -> str:
    """
    Set `pipeline.debug` to 0/1 without re-serializing the whole file (OpenCV is picky
    about float formatting from PyYAML dumps).
    """
    v = "1" if debug else "0"
    # We must only patch `pipeline.debug`, otherwise the C++ side won't emit
    # `outputs/calibration_model_comparison.json` and the GUI table stays empty.
    #
    # This function intentionally stays "regex/line based" to avoid YAML re-dumps,
    # but it narrows the search to the `pipeline:` indentation block.
    lines = text.splitlines(keepends=True)
    pipeline_line_re = re.compile(r"^(?P<indent>\s*)pipeline:\s*(?:#.*)?$")

    def _indent_len(s: str) -> int:
        # YAML indentation is generally spaces; we treat "number of leading spaces" as indent.
        return len(s) - len(s.lstrip(" "))

    for i, line in enumerate(lines):
        m = pipeline_line_re.match(line.rstrip("\n"))
        if not m:
            continue

        pipe_indent = _indent_len(line)

        # Find the indentation used for keys inside the pipeline block.
        inner_indent = None
        for j in range(i + 1, len(lines)):
            nxt = lines[j]
            if nxt.strip() == "" or nxt.lstrip().startswith("#"):
                continue
            nxt_indent = _indent_len(nxt)
            if nxt_indent <= pipe_indent:
                break
            inner_indent = " " * nxt_indent
            break

        found = False
        # Scan the block until indentation drops back to the pipeline level.
        for k in range(i + 1, len(lines)):
            cur = lines[k]
            if cur.strip() == "" or cur.lstrip().startswith("#"):
                continue
            cur_indent = _indent_len(cur)
            if cur_indent <= pipe_indent:
                break
            if re.match(r"^\s*debug:\s*\S+", cur.rstrip("\n")):
                # Replace the whole value portion, keeping indentation and optional trailing comment.
                cur_no_nl = cur.rstrip("\n")
                new_no_nl = re.sub(
                    r"^(?P<indent>\s*debug:\s*)\S+",
                    rf"\g<indent>{v}",
                    cur_no_nl,
                    count=1,
                )
                lines[k] = new_no_nl + ("\n" if cur.endswith("\n") else "")
                found = True
                break

        if found:
            return "".join(lines)

        # No `debug:` key inside the pipeline block yet; insert one.
        insert_indent = (
            inner_indent if inner_indent is not None else (" " * (pipe_indent + 2))
        )
        lines.insert(i + 1, f"{insert_indent}debug: {v}\n")
        return "".join(lines)

    # Fallback: if we couldn't locate a `pipeline:` block for any reason,
    # patch the first top-level `debug:` we find (legacy behavior).
    if re.search(r"(?m)^\s*debug:\s*\S+", text):
        return re.sub(r"(?m)^(\s*)debug:\s*\S+\s*$", rf"\1debug: {v}", text, count=1)

    # Last resort: insert right after a `pipeline:` line (best-effort).
    out: list[str] = []
    for line in lines:
        out.append(line)
        if re.match(r"^\s*pipeline:\s*$", line.rstrip("\n")):
            out.append(f"  debug: {v}\n")
    return "".join(out)


def _patch_mode_line(text: str, mode: str) -> str:
    """Set top-level ``mode: single`` or ``mode: compare-all`` without full YAML round-trip."""
    if mode not in ("single", "compare-all"):
        raise ValueError(f"run_mode must be single or compare-all, got {mode!r}")
    if re.search(r"(?m)^\s*mode:\s*\S+", text):
        return re.sub(r"(?m)^(\s*)mode:\s*\S+\s*$", rf"\1mode: {mode}", text, count=1)
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    inserted = False
    for i, line in enumerate(lines):
        out.append(line)
        if not inserted and re.match(r"^\s*config_version:\s*\d+", line.rstrip("\n")):
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if not re.match(r"^\s*mode:\s*", nxt):
                out.append(f"mode: {mode}\n")
                inserted = True
    if inserted:
        return "".join(out)
    m = re.search(r"(?m)^---\s*\n", text)
    if m:
        pos = m.end()
        return text[:pos] + f"mode: {mode}\n" + text[pos:]
    raise ValueError(
        "Config has no `mode:` line and no `---` document start; add `mode: single` or `mode: compare-all`."
    )


def _patch_paths_target_config_line(text: str, new_basename: str) -> str:
    """Set paths.target_config to a filename under the workspace cwd."""
    return re.sub(
        r"(?m)^(\s*target_config:\s*)(.*)$",
        rf'\1"{new_basename}"',
        text,
        count=1,
    )


def prepare_run_workspace(
    *,
    config_src: Path,
    image_path: Path,
    debug: bool,
    image_paths: Sequence[Path] | None = None,
    run_mode: str = "single",
    output_root: Path | None = None,
) -> tuple[Path, Path, Path]:
    """
    Create a temp workspace, copy config and inputs, set pipeline.debug from @p debug.

    When @p run_mode is ``compare-all`` (GUI: *Camera model analysis*), ``mode: compare-all`` is written into the workspace YAML.
    That mode also forces ``pipeline.debug: 1`` so the binary writes ``calibration_model_comparison.json``.

    When @p image_path is a directory and @p image_paths is set, only those files are copied
    (must exist under that directory). Otherwise the whole directory is copied.

    Returns:
        (workspace_dir, path_to_run_yaml, path_to_pass_to_--image)
    """
    config_src = config_src.resolve()
    image_path = image_path.resolve()
    if not config_src.is_file():
        raise FileNotFoundError(f"Config not found: {config_src}")
    if not image_path.exists():
        raise FileNotFoundError(f"Image path not found: {image_path}")

    if output_root is not None:
        output_root = output_root.expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        workspace = Path(mkdtemp(prefix="calibcore_gui_run_", dir=str(output_root)))
    else:
        workspace = Path(mkdtemp(prefix="calibcore_gui_run_"))

    cfg = _load_run_yaml(config_src)
    text = config_src.read_text(encoding="utf-8", errors="replace")
    text = _patch_mode_line(text, run_mode)
    effective_debug = bool(debug) or (run_mode == "compare-all")
    text = _patch_pipeline_debug_line(text, effective_debug)

    tc = ""
    paths_obj = cfg.get("paths")
    if isinstance(paths_obj, dict):
        tc = str(paths_obj.get("target_config") or "").strip()
    if not tc:
        tc = str(cfg.get("target_config") or "").strip()

    if tc:
        src_tc = Path(tc)
        if not src_tc.is_file():
            rel = config_src.parent / tc
            if rel.is_file():
                src_tc = rel
        if src_tc.is_file():
            dest_name = src_tc.name
            shutil.copy2(src_tc, workspace / dest_name)
            text = _patch_paths_target_config_line(text, dest_name)

    run_yaml = workspace / "run.yaml"
    run_yaml.write_text(text, encoding="utf-8")

    if image_path.is_dir():
        dest_dir = workspace / "input_images"
        dest_dir.mkdir(parents=True, exist_ok=False)
        root = image_path.resolve()
        if image_paths is not None:
            if not image_paths:
                raise ValueError("image_paths is empty — select at least one image.")
            for src in image_paths:
                sp = Path(src).resolve()
                if not sp.is_file():
                    raise FileNotFoundError(f"Not a file: {sp}")
                try:
                    sp.relative_to(root)
                except ValueError as e:
                    raise ValueError(
                        f"Image must be under the input folder {root}: {sp}"
                    ) from e
                shutil.copy2(sp, dest_dir / sp.name)
        else:
            shutil.copytree(image_path, dest_dir, dirs_exist_ok=False)
        image_arg = dest_dir
    else:
        dest_file = workspace / image_path.name
        shutil.copy2(image_path, dest_file)
        image_arg = dest_file

    return workspace, run_yaml, image_arg

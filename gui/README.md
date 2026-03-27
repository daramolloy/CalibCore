# CalibCore — desktop GUI (PySide6)

This package provides a **PyQt (PySide6)** front end that runs the existing **`CalibCore`** executable in a per-job workspace and displays **JSON results**, **EEPROM export**, **debug images** under `outputs/viz/`, **HTML/Markdown summaries**, and **camera model analysis** (all models, ranked by MAE) when present.

## Install (development)

From the repository root (with your virtualenv activated):

```bash
pip install -e ".[gui]"
```

Or with uv:

```bash
uv pip install -e ".[gui]"
```

When you launch the GUI from a **source checkout** of this repo, the **Inputs** fields are pre-filled with the checkerboard example: `tests/test_images/run_checkerboard.yaml` and `tests/test_images/Checkerboard/`. (If the repo root cannot be detected, the fields stay empty.)

## Run

```bash
calibcore-gui
```

or:

```bash
python -m calibcore_gui
```

(`PYTHONPATH` is not needed after an editable install.)

### Linux (development)

1. **Build the C++ app** (from the repository root):

   ```bash
   cmake --preset default
   cmake --build --preset default
   ```

   The GUI looks for `build/default/CalibCore` (and `build/release/...`) automatically when you run from the cloned tree—no need to install the binary into `PATH` for local work.

2. **Install Python deps** (venv or uv):

   ```bash
   uv pip install -e ".[gui]"
   ```

3. **Start the GUI**:

   ```bash
   calibcore-gui
   ```

   Or use the helper (sets `CALIBCORE_EXE` if the default build exists):

   ```bash
   ./scripts/run_calibcore_gui.sh
   ```

4. **Display server**: Qt needs a working display. On **WSL2**, use **WSLg** (Windows 11) or an **X server**; on a headless machine, you only get a window if you forward X11/Wayland.

5. **If Qt fails to start** with *Could not load the Qt platform plugin "xcb"* (or similar), install common XCB packages, e.g. on Ubuntu:

   ```bash
   sudo apt install -y libxcb-cursor0 libxcb-xinerama0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-image0
   ```

## Locating the calibration binary

The GUI resolves the backend automatically **without** `PATH` or env vars when you work in this repository:

1. **Repository root** is detected from the installed `calibcore_gui` package (`gui/calibcore_gui/…`) **or** by walking **upward from the current working directory** until it finds this repo’s `CMakeLists.txt` and `apps/CalibCore/main.cpp`.
2. Under **`build/<preset>/`**, it looks for `CalibCore` (or `.exe` on Windows) in this order: **`release`** → **`default`** → **`analyze`** → **`asan-ubsan`** → any other `build/*` preset folder (sorted by name).

Explicit overrides (still supported):

1. **`CALIBCORE_EXE`** — absolute path to the calibration executable.
2. **PyInstaller bundle** — next to the packaged GUI (same folder as `calibcore-gui` / `calibcore-gui.exe`).
3. **Directory of `sys.argv[0]`** (e.g. helper script next to the binary).
4. **`PATH`** — `CalibCore` / `CalibCore.exe`.

## Windows packaging

See [`pyinstaller.spec`](pyinstaller.spec). Typical flow:

1. Build **Release** `CalibCore.exe` and collect required DLLs (OpenCV, Ceres, etc.) per your Windows build instructions.
2. Run PyInstaller against this folder’s `calibcore_gui` package (onedir recommended for Qt).
3. Ship a **zip** containing the PyInstaller output **and** `CalibCore.exe` (plus its DLLs) **next to** `calibcore-gui.exe`, or document a `bin/` subfolder if you customize the resolver.

PySide6 is **LGPL**; PyQt6 is **GPL** unless you hold a commercial Qt license—choose based on how you redistribute the app.

## License

Same as the parent repository.

"""Main PyQt window for CalibCore GUI."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from PySide6.QtCore import QElapsedTimer, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QAction,
    QDesktopServices,
    QIcon,
    QImage,
    QPainter,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QGraphicsScene,
    QGraphicsView,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

try:
    # Needed for embedded Plotly HTML.
    from PySide6.QtWebEngineWidgets import QWebEngineView
except Exception:  # noqa: BLE001
    QWebEngineView = None  # type: ignore[assignment]

from .binary_resolver import get_last_resolution_error, resolve_calibcore_binary
from .example_paths import default_checkerboard_example
from .runner import CalibrationProcess
from .styles import apply_theme, configure_application
from .workspace import prepare_run_workspace


class ImagePreview(QGraphicsView):
    """Interactive image preview: mouse-centered wheel zoom + drag to pan."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("imagePreview")

        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self.setRenderHints(
            QPainter.RenderHint.SmoothPixmapTransform | QPainter.RenderHint.Antialiasing
        )
        self.setBackgroundBrush(Qt.GlobalColor.black)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        self._pixmap_item: object | None = None
        self._fit_on_next_resize = False
        self.resetTransform()
        self._set_placeholder("No image")

    def set_image_path(self, path: Path | None) -> None:
        if path is None or not path.is_file():
            self.resetTransform()
            self._scene.clear()
            self._pixmap_item = None
            self._set_placeholder("No image")
            return

        img = QImage(str(path))
        if img.isNull():
            self.resetTransform()
            self._scene.clear()
            self._pixmap_item = None
            self._set_placeholder("Could not load image")
            return

        pix = QPixmap.fromImage(img)
        self._scene.clear()
        self._pixmap_item = self._scene.addPixmap(pix)
        self.resetTransform()
        rect = self._pixmap_item.boundingRect()
        self.setSceneRect(rect)
        self._fit_on_next_resize = True
        self._set_fit_to_view()

    def _set_placeholder(self, text: str) -> None:
        self._scene.clear()
        t = self._scene.addText(text)
        t.setDefaultTextColor(Qt.GlobalColor.white)
        # Put it roughly in the center; QGraphicsScene starts at (0,0) anyway.
        t.setPos(0, 0)
        self.setSceneRect(t.boundingRect())

    def _set_fit_to_view(self) -> None:
        if self._pixmap_item is None:
            return
        rect = self._pixmap_item.boundingRect()
        if rect.width() <= 0 or rect.height() <= 0:
            return
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self._fit_on_next_resize and self._pixmap_item is not None:
            self._set_fit_to_view()
            self._fit_on_next_resize = False

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pixmap_item is None:
            return

        delta = event.angleDelta().y()
        if delta == 0:
            return

        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        cur = float(self.transform().m11())
        if cur <= 0.0:
            cur = 1.0

        min_scale = 0.1
        max_scale = 8.0
        new_scale = cur * factor
        if new_scale < min_scale:
            factor = min_scale / cur
        elif new_scale > max_scale:
            factor = max_scale / cur

        self.scale(factor, factor)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("CalibCore")
        self.resize(1280, 720)
        self.setMinimumSize(960, 640)

        self._ucc = resolve_calibcore_binary()
        self._workspace: Path | None = None
        self._cancelled_run = False
        self._last_run_mode = "single"
        self._compare_total_models = 0
        self._progress_max_steps = 6
        self._progress_current_step = 0
        self._runner = CalibrationProcess(self._ucc, self) if self._ucc else None
        if self._runner:
            self._connect_runner_signals(self._runner)

        # Default output root (runs create a per-run subfolder inside this directory).
        self._default_output_root = str(Path(__file__).resolve().parents[2] / "outputs")

        self._run_elapsed_timer = QTimer(self)
        self._run_elapsed_timer.setInterval(1000)
        self._run_elapsed_timer.timeout.connect(self._tick_run_elapsed)
        self._run_elapsed_base = QElapsedTimer()

        self._build_menu()
        self.statusBar().showMessage(
            "Ready — use Input, then Run; review Results, Console, or Debug tools."
        )
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QFrame()
        header.setObjectName("headerBar")
        header_l = QVBoxLayout(header)
        header_l.setContentsMargins(20, 16, 20, 16)
        header_l.setSpacing(4)
        header_row = QHBoxLayout()
        header_row.setSpacing(12)
        title_block = QVBoxLayout()
        title_block.setSpacing(4)
        title = QLabel("CalibCore")
        title.setObjectName("headerTitle")
        title_block.addWidget(title)
        header_row.addLayout(title_block, 1)

        theme_label = QLabel("Theme:")
        theme_label.setObjectName("headerThemeLabel")
        self._theme_combo = QComboBox()
        self._theme_combo.addItem("Dark", "dark")
        self._theme_combo.addItem("Light", "light")
        self._theme_combo.setObjectName("headerThemeCombo")
        self._theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        header_row.addWidget(theme_label)
        header_row.addWidget(self._theme_combo)
        header_l.addLayout(header_row)
        root.addWidget(header)

        self._main_tabs = QTabWidget()
        self._main_tabs.setDocumentMode(True)
        self._main_tabs.setTabPosition(QTabWidget.TabPosition.North)

        input_page = QWidget()
        layout = QVBoxLayout(input_page)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        bin_row = QHBoxLayout()
        self._bin_label = QLabel()
        self._bin_label.setObjectName("binaryStatus")
        self._bin_label.setWordWrap(True)
        self._refresh_bin_display()
        bin_row.addWidget(self._bin_label, 1)
        browse_bin = QPushButton("Locate binary…")
        browse_bin.clicked.connect(self._browse_binary)
        bin_row.addWidget(browse_bin)
        layout.addLayout(bin_row)

        io = QGroupBox("Inputs")
        io_l = QVBoxLayout(io)
        cfg_row = QHBoxLayout()
        self._config_edit = QPlainTextEdit()
        self._config_edit.setPlaceholderText("Path to run YAML/JSON…")
        self._config_edit.setMaximumHeight(72)
        cfg_row.addWidget(self._config_edit, 1)
        bc = QPushButton("Browse…")
        bc.setToolTip("Choose run configuration file")
        bc.clicked.connect(self._browse_config)
        cfg_row.addWidget(bc)
        io_l.addLayout(cfg_row)

        img_row = QHBoxLayout()
        self._image_edit = QPlainTextEdit()
        self._image_edit.setPlaceholderText("Image folder or single image file…")
        self._image_edit.setMaximumHeight(72)
        img_row.addWidget(self._image_edit, 1)
        bi = QPushButton("Browse…")
        bi.setToolTip(
            "Choose image folder (or cancel folder dialog to pick a single file)"
        )
        bi.clicked.connect(self._browse_images)
        img_row.addWidget(bi)
        io_l.addLayout(img_row)

        out_row = QHBoxLayout()
        self._output_dir_edit = QPlainTextEdit()
        self._output_dir_edit.setPlaceholderText(
            "Output directory (base folder for runs)…"
        )
        self._output_dir_edit.setMaximumHeight(54)
        self._output_dir_edit.setPlainText(self._default_output_root)
        out_row.addWidget(self._output_dir_edit, 1)
        bo = QPushButton("Browse…")
        bo.setToolTip("Choose output directory (a per-run folder is created inside it)")
        bo.clicked.connect(self._browse_output_dir)
        out_row.addWidget(bo)
        io_l.addLayout(out_row)

        frames_box = QGroupBox("Frames to include (folder runs only)")
        frames_l = QVBoxLayout(frames_box)
        frames_btns = QHBoxLayout()
        ref_fr = QPushButton("Refresh list")
        ref_fr.setToolTip("Reload images from the folder path above")
        ref_fr.clicked.connect(self._reload_frames_from_image_path)
        sel_all = QPushButton("Select all")
        sel_all.clicked.connect(self._select_all_frames)
        sel_none = QPushButton("Select none")
        sel_none.clicked.connect(self._select_no_frames)
        frames_btns.addWidget(ref_fr)
        frames_btns.addWidget(sel_all)
        frames_btns.addWidget(sel_none)
        frames_btns.addStretch(1)
        frames_l.addLayout(frames_btns)
        self._frame_list = QListWidget()
        self._frame_list.setIconSize(QSize(96, 96))
        self._frame_list.setMinimumHeight(200)
        self._frame_list.setViewMode(QListWidget.ViewMode.IconMode)
        self._frame_list.setFlow(QListWidget.Flow.LeftToRight)
        self._frame_list.setWrapping(True)
        self._frame_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self._frame_list.setMovement(QListWidget.Movement.Static)
        self._frame_list.setGridSize(QSize(140, 132))
        self._frame_list.setSpacing(8)
        frames_l.addWidget(self._frame_list)
        io_l.addWidget(frames_box)

        ex_cfg, ex_img = default_checkerboard_example()
        if ex_cfg is not None:
            self._config_edit.setPlainText(str(ex_cfg))
        if ex_img is not None:
            self._image_edit.setPlainText(str(ex_img))

        self._try_reload_frame_list()

        self._debug_cb = QCheckBox(
            "Debug diagnostics (viz, summaries, runtime profile)"
        )
        self._debug_cb.setChecked(True)
        self._debug_cb.setToolTip(
            "Sets pipeline.debug — writes outputs/viz, HTML/MD summaries when enabled"
        )

        layout.addWidget(io)

        layout.addStretch(1)
        layout.addWidget(self._debug_cb)

        run_row = QHBoxLayout()
        run_row.setSpacing(10)
        self._run_btn = QPushButton("Run calibration")
        self._run_btn.setObjectName("primaryButton")
        self._run_btn.setMinimumWidth(160)
        self._run_btn.clicked.connect(self._run)
        self._stop_btn = QPushButton("Stop")
        self._stop_btn.setObjectName("dangerButton")
        self._stop_btn.setMinimumWidth(100)
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._stop)
        run_row.addWidget(self._run_btn)
        run_row.addWidget(self._stop_btn)
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setVisible(False)
        run_row.addWidget(self._progress, 1)
        layout.addLayout(run_row)
        self._main_tabs.addTab(input_page, "Input")

        self._results_split = QSplitter(Qt.Orientation.Vertical)
        self._per_frame_table = QTableWidget()
        self._per_frame_table.setAlternatingRowColors(True)
        self._per_frame_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._per_frame_table.setShowGrid(True)
        self._per_frame_table.setMinimumHeight(160)
        self._per_frame_table.setColumnCount(5)
        self._per_frame_table.setHorizontalHeaderLabels(
            ["Frame", "RMS (px)", "Max (px)", "Mean abs (px)", "Points"],
        )
        self._per_frame_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        for col in range(1, 5):
            self._per_frame_table.horizontalHeader().setSectionResizeMode(
                col, QHeaderView.ResizeMode.ResizeToContents
            )
        self._per_frame_hint = QLabel(
            "After a solve, rows are sorted by RMS (worst first). Uncheck bad frames under "
            "<b>Frames to include</b> on the <b>Input & settings</b> tab, then Run again."
        )
        self._per_frame_hint.setWordWrap(True)
        self._per_frame_hint.setObjectName("perFrameHint")
        results_upper = QWidget()
        ru_l = QVBoxLayout(results_upper)
        ru_l.setContentsMargins(0, 0, 0, 0)
        ru_l.addWidget(self._per_frame_hint)
        ru_l.addWidget(self._per_frame_table, 1)
        self._results_text = QPlainTextEdit()
        self._results_text.setReadOnly(True)
        self._results_split.addWidget(results_upper)
        self._results_split.addWidget(self._results_text)
        self._results_split.setStretchFactor(0, 0)
        self._results_split.setStretchFactor(1, 1)
        self._main_tabs.addTab(self._results_split, "Results")

        console_page = QWidget()
        console_outer = QVBoxLayout(console_page)
        console_outer.setContentsMargins(8, 8, 8, 8)
        console_outer.setSpacing(8)
        self._log = QPlainTextEdit()
        self._log.setObjectName("logPane")
        self._log.setReadOnly(True)
        self._log.setPlaceholderText("Stdout/stderr from CalibCore…")
        console_outer.addWidget(self._log, 1)
        self._main_tabs.addTab(console_page, "Console")

        debug_page = QWidget()
        debug_outer = QVBoxLayout(debug_page)
        debug_outer.setContentsMargins(8, 8, 8, 8)
        debug_outer.setSpacing(8)
        self._debug_inner_tabs = QTabWidget()
        self._debug_inner_tabs.setDocumentMode(True)
        viz_w = QWidget()
        viz_l = QHBoxLayout(viz_w)
        viz_l.setSpacing(12)
        self._viz_list = QListWidget()
        self._viz_list.setMinimumWidth(240)
        self._viz_list.currentItemChanged.connect(self._on_viz_selected)
        viz_l.addWidget(self._viz_list)

        self._viz_stack = QStackedWidget()

        # Image view
        self._preview = ImagePreview()
        self._viz_stack.addWidget(self._preview)

        # Plotly view (if QtWebEngine is available)
        if QWebEngineView is not None:
            self._plot_web_view = QWebEngineView()
            self._viz_stack.addWidget(self._plot_web_view)
        else:
            self._plot_web_view = None
            msg = QLabel("Interactive Plotly requires Qt WebEngine (QWebEngineView).")
            msg.setWordWrap(True)
            msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._plotly_msg = msg
            self._viz_stack.addWidget(self._plotly_msg)

        viz_l.addWidget(self._viz_stack, 1)
        self._debug_inner_tabs.addTab(viz_w, "Visualization")

        compare_w = QWidget()
        compare_l = QVBoxLayout(compare_w)
        compare_l.setContentsMargins(0, 0, 0, 0)
        compare_l.setSpacing(8)

        self._compare_models_btn = QPushButton(
            "Run camera model analysis (compare all)"
        )
        self._compare_models_btn.setObjectName("primaryButton")
        self._compare_models_btn.clicked.connect(self._run_camera_model_analysis)
        self._compare_models_btn.setToolTip(
            "Runs all supported intrinsic models, ranks them by MAE (lower is better), "
            "and writes outputs/calibration_model_comparison.json (with debug enabled)."
        )
        self._compare_models_btn.setEnabled(False)
        compare_l.addWidget(self._compare_models_btn)

        self._compare_table = QTableWidget()
        self._compare_table.setAlternatingRowColors(True)
        self._compare_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._compare_table.setShowGrid(True)
        compare_l.addWidget(self._compare_table, 1)

        self._debug_inner_tabs.addTab(compare_w, "Camera model analysis")

        debug_outer.addWidget(self._debug_inner_tabs, 1)
        self._main_tabs.addTab(debug_page, "Debug tools")

        root.addWidget(self._main_tabs, 1)

    def _build_menu(self) -> None:
        open_json = QAction("Save JSON as…", self)
        open_json.triggered.connect(self._save_json_as)
        open_eeprom = QAction("Save EEPROM as…", self)
        open_eeprom.triggered.connect(self._save_eeprom_as)
        open_out = QAction("Open outputs folder…", self)
        open_out.triggered.connect(self._open_outputs_folder)

        file_menu = self.menuBar().addMenu("File")
        file_menu.addAction(open_json)
        file_menu.addAction(open_eeprom)
        file_menu.addAction(open_out)

        help_menu = self.menuBar().addMenu("Help")
        stuck = QAction("Run seems stuck or slow…", self)
        stuck.triggered.connect(self._show_stuck_help)
        help_menu.addAction(stuck)

    def _show_stuck_help(self) -> None:
        QMessageBox.information(
            self,
            "Run seems stuck or slow",
            "<p><b>Input & settings</b> tab: for folder runs, uncheck thumbnails you do not want — only "
            "checked images are sent to calibration.</p>"
            "<p><b>Backend:</b> timed-out or empty detections are <b>skipped</b>; the solve uses the "
            "remaining frames (you need at least one good frame).</p>"
            "<p><b>Long runs are normal</b> on large sets — use the status bar for elapsed time.</p>"
            "<p><b>Stop</b> cancels the calibration process.</p>"
            "<p><b>Compare all:</b> after you run the normal calibration, open "
            "<b>Debug tools → Camera model analysis</b> and click the "
            "<b>Run camera model analysis (compare all)</b> button to rank camera models by MAE. "
            "The normal <b>Run calibration</b> button uses the YAML <code>modules.camera_model</code>.</p>"
            "<p>After a successful solve, open the <b>Results</b> tab for <b>per-image reprojection</b> "
            "(worst first). Process output lives under <b>Console</b> and <b>Debug tools</b>.</p>"
            "<p>If <b>every</b> frame fails, raise <b>pipeline.detection_timeout_ms</b> or fix the target/config.</p>"
            "<p>If nothing starts, use <b>Locate binary…</b> and confirm the path is correct.</p>",
        )

    def _refresh_bin_display(self) -> None:
        if self._ucc and self._ucc.is_file():
            self._bin_label.setText(f"Binary: {self._ucc}")
        else:
            err = get_last_resolution_error()
            if err:
                self._bin_label.setText(
                    "Binary: ambiguous (multiple found) — use Locate binary… to choose one"
                )
                if hasattr(self, "_log"):
                    self._append_log(f"[gui] {err}\n")
            else:
                self._bin_label.setText(
                    "Binary: not found — set CALIBCORE_EXE or use Locate"
                )

    def _browse_binary(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "CalibCore executable",
            "",
            "Executable (CalibCore CalibCore.exe);;All (*)",
        )
        if path:
            self._ucc = Path(path)
            if self._runner:
                self._runner.deleteLater()
            self._runner = CalibrationProcess(self._ucc, self)
            self._connect_runner_signals(self._runner)
            self._refresh_bin_display()

    def _connect_runner_signals(self, runner: CalibrationProcess) -> None:
        runner.log_line.connect(self._append_log)
        runner.finished.connect(self._on_run_finished)

    def _on_theme_changed(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        theme = str(self._theme_combo.currentData() or "dark")
        apply_theme(app, theme)

    def _tick_run_elapsed(self) -> None:
        secs = self._run_elapsed_base.elapsed() // 1000
        m, s = divmod(secs, 60)
        self.statusBar().showMessage(
            f"Running calibration… {m:02d}:{s:02d} — use Stop to cancel. "
            "If the log stops updating, see detection_timeout_ms in your YAML."
        )

    def _browse_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Run configuration",
            "",
            "YAML/JSON (*.yaml *.yml *.json);;All (*)",
        )
        if path:
            self._config_edit.setPlainText(path)

    def _browse_images(self) -> None:
        # Prefer directory; allow file pick for DoE
        path = QFileDialog.getExistingDirectory(self, "Image folder")
        if path:
            self._image_edit.setPlainText(path)
            return
        fpath, _ = QFileDialog.getOpenFileName(
            self,
            "Single image (e.g. DoE)",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All (*)",
        )
        if fpath:
            self._image_edit.setPlainText(fpath)
        self._try_reload_frame_list()

    def _browse_output_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Output directory")
        if path:
            self._output_dir_edit.setPlainText(path)

    def _try_reload_frame_list(self) -> None:
        self._frame_list.clear()
        txt = self._image_edit.toPlainText().strip().splitlines()
        if not txt:
            return
        p = Path(txt[0].strip())
        if not p.is_dir():
            return
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
        for child in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            if not child.is_file() or child.suffix.lower() not in exts:
                continue
            img = QImage(str(child))
            if img.isNull():
                continue
            it = QListWidgetItem(child.name)
            it.setFlags(
                it.flags() | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable
            )
            it.setData(Qt.ItemDataRole.UserRole, str(child.resolve()))
            it.setCheckState(Qt.CheckState.Checked)
            pm = QPixmap.fromImage(
                img.scaled(
                    96,
                    96,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            it.setIcon(QIcon(pm))
            self._frame_list.addItem(it)

    def _reload_frames_from_image_path(self) -> None:
        self._try_reload_frame_list()

    def _selected_frame_paths(self) -> list[Path]:
        out: list[Path] = []
        for row in range(self._frame_list.count()):
            it = self._frame_list.item(row)
            if it.checkState() == Qt.CheckState.Checked:
                raw = it.data(Qt.ItemDataRole.UserRole)
                if raw:
                    out.append(Path(str(raw)))
        return out

    def _select_all_frames(self) -> None:
        for row in range(self._frame_list.count()):
            self._frame_list.item(row).setCheckState(Qt.CheckState.Checked)

    def _select_no_frames(self) -> None:
        for row in range(self._frame_list.count()):
            self._frame_list.item(row).setCheckState(Qt.CheckState.Unchecked)

    def _append_log(self, line: str) -> None:
        self._maybe_update_progress_from_log(line)
        self._log.appendPlainText(line)

    def _maybe_update_progress_from_log(self, line: str) -> None:
        """
        Best-effort determinate progress parsing from CalibCore stdout.
        Falls back silently if patterns are not found.
        """
        s = line.strip()

        # Compare-all detailed progress: total models + current [i/N].
        total_m = re.search(r"compare-all:\s*total models to solve:\s*(\d+)", s)
        if total_m:
            try:
                total = int(total_m.group(1))
            except ValueError:
                total = 0
            if total > 0:
                self._compare_total_models = total
                self._progress.setRange(0, total)
                self._progress.setValue(0)
                self.statusBar().showMessage(
                    f"Camera model analysis: point detection complete, solving 0/{total} models…"
                )
            return

        solve_m = re.search(
            r"compare-all:\s*solving model\s*\[(\d+)/(\d+)\]\s*(.+)$", s
        )
        if solve_m:
            try:
                idx = int(solve_m.group(1))
                total = int(solve_m.group(2))
            except ValueError:
                idx, total = 0, 0
            model_label = solve_m.group(3).strip()
            if total > 0:
                self._compare_total_models = total
                self._progress.setRange(0, total)
                self._progress.setValue(min(max(idx, 0), total))
                self.statusBar().showMessage(
                    f"Camera model analysis: solving {model_label} ({idx}/{total})…"
                )
            else:
                self.statusBar().showMessage(
                    f"Camera model analysis: solving {model_label}…"
                )
            return

        def bump(step: int, msg: str) -> None:
            if step <= self._progress_current_step:
                return
            self._progress_current_step = step
            self._progress.setValue(step)
            self.statusBar().showMessage(msg, 5000)

        # Steps: 0=init, 1=frames, 2=detection, 3=solve/compare, 4=viz, 5=write json, 6=done
        if "Frame load time:" in s or "Loaded frames:" in s:
            bump(1, "Loaded frames…")
            return
        if "Detection time:" in s or "detection_quality" in s:
            bump(2, "Detection complete…")
            return
        if (
            "Solve time:" in s
            or "Best model:" in s
            or "Model comparison (best first):" in s
        ):
            bump(3, "Solve/analysis running…")
            return
        if "Visualisation time:" in s or "Wrote visualisations:" in s:
            bump(4, "Generating visualisations…")
            return
        if "Wrote JSON:" in s or "Wrote model comparison JSON:" in s:
            bump(5, "Writing results…")
            return
        if "CalibCore finished" in s or "Process exited with code" in s:
            bump(6, "Finished.")
            return

    def _on_run_mode_changed(self) -> None:
        # Run mode selector was removed; keep as no-op for compatibility with older UI layouts.
        return

    def _run(self) -> None:
        if not self._ucc or not self._ucc.is_file():
            QMessageBox.warning(self, "Binary", "Set the CalibCore executable first.")
            return
        cfg_text = self._config_edit.toPlainText().strip().splitlines()
        img_text = self._image_edit.toPlainText().strip().splitlines()
        if not cfg_text or not img_text:
            QMessageBox.warning(self, "Inputs", "Select config file and image path.")
            return
        config_path = Path(cfg_text[0].strip())
        image_path = Path(img_text[0].strip())
        out_lines = self._output_dir_edit.toPlainText().strip().splitlines()
        output_root = (
            Path(out_lines[0].strip()) if out_lines else Path(self._default_output_root)
        )
        self._cancelled_run = False
        try:
            if image_path.is_dir():
                selected = self._selected_frame_paths()
                if not selected:
                    QMessageBox.warning(
                        self,
                        "Frames",
                        "Select at least one image in the list, or click Refresh after choosing a folder.",
                    )
                    return
                workspace, run_yaml, image_arg = prepare_run_workspace(
                    config_src=config_path,
                    image_path=image_path,
                    debug=self._debug_cb.isChecked(),
                    image_paths=selected,
                    run_mode="single",
                    output_root=output_root,
                )
            else:
                workspace, run_yaml, image_arg = prepare_run_workspace(
                    config_src=config_path,
                    image_path=image_path,
                    debug=self._debug_cb.isChecked(),
                    run_mode="single",
                    output_root=output_root,
                )
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Workspace", str(e))
            return

        self._workspace = workspace
        self._log.clear()
        self._results_text.clear()
        self._per_frame_table.setRowCount(0)
        self._viz_list.clear()
        self._preview.set_image_path(None)
        self._compare_table.setRowCount(0)
        self._progress_current_step = 0
        self._compare_total_models = 0
        self._progress.setRange(0, self._progress_max_steps)
        self._progress.setValue(0)

        self._run_btn.setEnabled(False)
        self._compare_models_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._progress.setVisible(True)
        self._run_elapsed_base.start()
        self._run_elapsed_timer.start()
        self.statusBar().showMessage(
            "Running calibration… 00:00 — this can take several minutes on large image sets."
        )

        assert self._runner is not None
        self._append_log(
            "\n--- If you see detection timeouts, increase pipeline.detection_timeout_ms in your config. ---\n"
        )
        self._per_frame_hint.setText(
            "After a solve, rows are sorted by RMS (worst first). Uncheck bad frames under "
            "<b>Frames to include</b> on the <b>Input & settings</b> tab, then Run again."
        )
        # Switch to Console so the user sees live process output.
        self._main_tabs.setCurrentIndex(2)
        self._runner.start_run(workspace, run_yaml, image_arg)

    def _run_camera_model_analysis(self) -> None:
        if not self._ucc or not self._ucc.is_file():
            QMessageBox.warning(self, "Binary", "Set the CalibCore executable first.")
            return

        cfg_text = self._config_edit.toPlainText().strip().splitlines()
        img_text = self._image_edit.toPlainText().strip().splitlines()
        if not cfg_text or not img_text:
            QMessageBox.warning(self, "Inputs", "Select config file and image path.")
            return

        config_path = Path(cfg_text[0].strip())
        image_path = Path(img_text[0].strip())
        out_lines = self._output_dir_edit.toPlainText().strip().splitlines()
        output_root = (
            Path(out_lines[0].strip()) if out_lines else Path(self._default_output_root)
        )

        self._cancelled_run = False
        try:
            if image_path.is_dir():
                selected = self._selected_frame_paths()
                if not selected:
                    QMessageBox.warning(
                        self,
                        "Frames",
                        "Select at least one image in the list, or click Refresh after choosing a folder.",
                    )
                    return
                workspace, run_yaml, image_arg = prepare_run_workspace(
                    config_src=config_path,
                    image_path=image_path,
                    debug=self._debug_cb.isChecked(),
                    image_paths=selected,
                    run_mode="compare-all",
                    output_root=output_root,
                )
            else:
                workspace, run_yaml, image_arg = prepare_run_workspace(
                    config_src=config_path,
                    image_path=image_path,
                    debug=self._debug_cb.isChecked(),
                    run_mode="compare-all",
                    output_root=output_root,
                )
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Workspace", str(e))
            return

        self._workspace = workspace
        self._log.clear()
        self._results_text.clear()
        self._per_frame_table.setRowCount(0)
        self._viz_list.clear()
        self._preview.set_image_path(None)
        self._compare_table.setRowCount(0)

        self._progress_current_step = 0
        self._compare_total_models = 0
        # Start indeterminate; compare-all parser will switch to [0..N] once total is known.
        self._progress.setRange(0, 0)
        self._progress.setValue(0)

        self._run_btn.setEnabled(False)
        self._compare_models_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._progress.setVisible(True)
        self._run_elapsed_base.start()
        self._run_elapsed_timer.start()

        self.statusBar().showMessage(
            "Running camera model analysis (compare all)…",
        )

        assert self._runner is not None
        self._append_log(
            "\n--- Comparing camera models: ranking by MAE (lower is better). ---\n"
        )
        self._per_frame_hint.setText(
            "Per-image reprojection diagnostics are still shown in the table above (worst RMS first). "
            "Use Debug tools → Camera model analysis for the ranked camera-model comparison."
        )
        # Switch to Console so the user sees live process output.
        self._main_tabs.setCurrentIndex(2)
        self._runner.start_run(workspace, run_yaml, image_arg)

    def _stop(self) -> None:
        if self._runner:
            self._cancelled_run = True
            self._runner.kill()

    def _on_run_finished(self, code: int, _ws: str) -> None:
        self._run_elapsed_timer.stop()
        self._run_btn.setEnabled(True)
        self._compare_models_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._progress.setVisible(False)
        self._append_log(f"\n--- Process exited with code {code} ---\n")
        if self._cancelled_run:
            self.statusBar().showMessage("Cancelled by user.", 10000)
            return
        self.statusBar().showMessage(
            f"Finished (exit code {code}). Open the Results tab; full log under Console.",
            12000,
        )
        if self._workspace:
            self._load_artifacts(self._workspace)

    def _outputs(self, root: Path) -> Path:
        return root / "outputs"

    def _fill_per_frame_table(self, data: dict) -> None:
        """Populate per-frame reprojection from calibration_result.json; worst RMS first."""
        raw = data.get("frameDiagnostics")
        if not isinstance(raw, list):
            self._per_frame_table.setRowCount(0)
            return

        def _num(row: dict, key: str) -> float | None:
            v = row.get(key)
            if v is None:
                return None
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        rows = sorted(
            raw,
            key=lambda r: _num(r, "rmsReprojectionError") or 0.0,
            reverse=True,
        )
        self._per_frame_table.setRowCount(len(rows))

        def _fmt(v: float | None) -> str:
            if v is None:
                return "—"
            return f"{v:.6g}"

        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            fid = str(row.get("frameId", ""))
            rms = _num(row, "rmsReprojectionError")
            mx = _num(row, "maxReprojectionError")
            mabs = _num(row, "meanAbsReprojectionError")
            pc = row.get("pointCount")
            pc_s = "" if pc is None else str(pc)

            self._per_frame_table.setItem(i, 0, QTableWidgetItem(fid))
            self._per_frame_table.setItem(i, 1, QTableWidgetItem(_fmt(rms)))
            self._per_frame_table.setItem(i, 2, QTableWidgetItem(_fmt(mx)))
            self._per_frame_table.setItem(i, 3, QTableWidgetItem(_fmt(mabs)))
            self._per_frame_table.setItem(i, 4, QTableWidgetItem(pc_s))

    def _load_artifacts(self, workspace: Path) -> None:
        out = self._outputs(workspace)
        js = out / "calibration_result.json"
        if js.is_file():
            try:
                with open(js, encoding="utf-8") as f:
                    data = json.load(f)
                self._fill_per_frame_table(data)
                summary_lines = [
                    "=== Summary ===",
                    f"Converged: {data.get('converged')}",
                    "",
                    "Per-image reprojection: see the table at the top of this tab (worst RMS first). "
                    "Uncheck bad frames under Frames to include (Input & settings tab), then Run again.",
                    "",
                ]
                if data.get("converged") is False:
                    summary_lines.append("Failure reason:")
                    summary_lines.append(str(data.get("solverSummary") or ""))
                    summary_lines.append("")
                q = data.get("quality") or {}
                summary_lines.append(
                    f"RMS reprojection (px): {q.get('rmsReprojectionError')}"
                )
                summary_lines.append(
                    f"Max reprojection (px): {q.get('maxReprojectionError')}"
                )
                intr = data.get("intrinsics") or {}
                summary_lines.append(
                    f"fx={intr.get('fx')} fy={intr.get('fy')} cx={intr.get('cx')} cy={intr.get('cy')}"
                )
                summary_lines.append("")
                summary_lines.append("--- Full JSON ---")
                summary_lines.append("")
                self._results_text.setPlainText(
                    "\n".join(summary_lines) + "\n" + json.dumps(data, indent=2)
                )
            except (OSError, json.JSONDecodeError) as e:
                self._per_frame_table.setRowCount(0)
                self._results_text.setPlainText(f"Could not parse JSON: {e}")
        else:
            self._per_frame_table.setRowCount(0)
            self._results_text.setPlainText(
                "No calibration_result.json (run may have failed early)."
            )

        comp = out / "calibration_model_comparison.json"
        if comp.is_file():
            try:
                with open(comp, encoding="utf-8") as f:
                    cdata = json.load(f)
                models = cdata.get("models") or []

                def _fmt_num(v: object) -> str:
                    if v is None:
                        return "—"
                    try:
                        return f"{float(v):.6g}"
                    except (TypeError, ValueError):
                        return str(v)

                def _fmt_bool(v: object) -> str:
                    if isinstance(v, bool):
                        return "yes" if v else "no"
                    if isinstance(v, str):
                        vv = v.strip().lower()
                        if vv in ("true", "1", "yes"):
                            return "yes"
                        if vv in ("false", "0", "no"):
                            return "no"
                    return str(v)

                self._compare_table.setColumnCount(8)
                self._compare_table.setHorizontalHeaderLabels(
                    [
                        "Model",
                        "Parameters",
                        "MAE (px)",
                        "RMS (px)",
                        "Max (px)",
                        "Solve time (ms)",
                        "Solver",
                        "Converged",
                    ],
                )
                self._compare_table.setRowCount(len(models))
                missing_new_fields = False
                for row, m in enumerate(models):
                    self._compare_table.setItem(
                        row, 0, QTableWidgetItem(str(m.get("modelId", "")))
                    )
                    param_summary = m.get("parameterSummary")
                    if not isinstance(param_summary, str) or not param_summary.strip():
                        param_summary = "—"
                        missing_new_fields = True
                    self._compare_table.setItem(row, 1, QTableWidgetItem(param_summary))
                    mae = m.get("meanAbsReprojectionErrorPx")
                    self._compare_table.setItem(row, 2, QTableWidgetItem(_fmt_num(mae)))
                    self._compare_table.setItem(
                        row,
                        3,
                        QTableWidgetItem(_fmt_num(m.get("rmsReprojectionError", None))),
                    )
                    self._compare_table.setItem(
                        row,
                        4,
                        QTableWidgetItem(_fmt_num(m.get("maxReprojectionError", None))),
                    )
                    self._compare_table.setItem(
                        row, 5, QTableWidgetItem(_fmt_num(m.get("solveTimeMs", None)))
                    )
                    if m.get("solveTimeMs", None) is None:
                        missing_new_fields = True
                    self._compare_table.setItem(
                        row, 6, QTableWidgetItem(str(m.get("solverSummary", ""))[:80])
                    )
                    self._compare_table.setItem(
                        row, 7, QTableWidgetItem(_fmt_bool(m.get("converged", None)))
                    )
                self._compare_table.horizontalHeader().setSectionResizeMode(
                    QHeaderView.ResizeMode.ResizeToContents
                )
                if missing_new_fields:
                    self._append_log(
                        "[gui] comparison JSON is missing parameterSummary/solveTimeMs for some rows. "
                        "This usually means an older calibration binary produced the file.\n"
                    )
            except (OSError, json.JSONDecodeError):
                pass

        viz = out / "viz"
        if viz.is_dir():
            image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
            plotly_backed_pngs = {
                "angular_resolution_vs_field_angle.png",
                "compare_all_angular_resolution_vs_field_angle.png",
                "compare_all_field_angle_error.png",
                "compare_all_radius_vs_field_angle.png",
                "field_angle_error.png",
                "pixel_radius_vs_field_angle.png",
                "coverage_map.png",
            }

            items: list[Path] = []
            for p in viz.iterdir():
                if p.is_dir():
                    continue
                if p.suffix.lower() in image_exts:
                    if p.name.lower() in plotly_backed_pngs:
                        continue
                    items.append(p)
                elif p.suffix.lower() == ".csv":
                    items.append(p)

            # Present "important" plots first, and push detection/debug images (often IMG_####.*) to the bottom.
            compare_all_priority = {
                "compare_all_field_angle_error.csv": 0,
                "compare_all_radius_vs_field_angle.csv": 1,
                "compare_all_angular_resolution_vs_field_angle.csv": 2,
            }
            single_priority = {
                "field_angle_error.csv": 10,
                "pixel_radius_vs_field_angle.csv": 11,
                "angular_resolution_vs_field_angle.csv": 12,
                "coverage_points.csv": 13,
                "per_frame_counts.csv": 14,
                "report.txt": 15,
            }

            def _is_detection_image(name: str) -> bool:
                n = name.lower()
                # Heuristic: camera frame dumps are typically IMG_####.png / img_####.jpg, etc.
                if not n.startswith("img_"):
                    return False
                tail = n[4:10]
                return any(ch.isdigit() for ch in tail)

            def _viz_sort_key(p: Path) -> tuple[int, int, str]:
                nm = p.name.lower()
                # 0: compare-all plots, 1: single-run plots, 2: other artifacts, 3: detection images last.
                if nm in compare_all_priority:
                    return (0, compare_all_priority[nm], nm)
                if nm in single_priority:
                    return (1, single_priority[nm], nm)
                if _is_detection_image(nm) and p.suffix.lower() in image_exts:
                    return (3, 0, nm)
                return (2, 0, nm)

            items = sorted(items, key=_viz_sort_key)
            for p in items:
                item = QListWidgetItem(p.name)
                item.setData(Qt.ItemDataRole.UserRole, str(p))
                self._viz_list.addItem(item)
            if items:
                # Prefer compare-all visuals when available so variants are visible by default.
                # `calibration_model_comparison.json` is only written in compare-all runs (debug enabled).
                preferred_row: int | None = None
                if comp.is_file():
                    for i, p in enumerate(items):
                        n = p.name.lower()
                        if (
                            n.startswith("compare_all_")
                            and p.suffix.lower() in image_exts
                        ):
                            preferred_row = i
                            break
                    if preferred_row is None:
                        for i, p in enumerate(items):
                            if p.name.lower().startswith("compare_all_"):
                                preferred_row = i
                                break
                self._viz_list.setCurrentRow(
                    0 if preferred_row is None else preferred_row
                )

    def _render_plotly_csv(self, csv_path: Path) -> None:
        if self._plot_web_view is None:
            # QWebEngineView import/runtime missing.
            if getattr(self, "_plotly_msg", None) is not None:
                self._plotly_msg.setText(
                    "Interactive Plotly requires Qt WebEngine (QWebEngineView)."
                )
                self._viz_stack.setCurrentWidget(self._plotly_msg)
            return

        try:
            import csv as _csv
            import plotly.graph_objects as go
        except Exception as e:  # noqa: BLE001
            if getattr(self, "_plotly_msg", None) is not None:
                self._plotly_msg.setText(f"Plotly unavailable: {e}")
                self._viz_stack.setCurrentWidget(self._plotly_msg)
            return

        stem = csv_path.name
        if stem == "compare_all_angular_resolution_vs_field_angle.csv":
            # Header: model_id,angle_deg,resolution_deg_per_px
            by_model: dict[str, list[tuple[float, float]]] = {}
            with open(csv_path, "r", encoding="utf-8") as f:
                rdr = _csv.DictReader(f)
                for row in rdr:
                    mid = (row.get("model_id") or "").strip()
                    if not mid:
                        continue
                    x = float(row.get("angle_deg") or 0.0)
                    y = float(row.get("resolution_deg_per_px") or 0.0)
                    by_model.setdefault(mid, []).append((x, y))

            fig = go.Figure()
            # Deterministic ordering: model name then by x.
            for mid in sorted(by_model.keys()):
                pts = sorted(by_model[mid], key=lambda t: t[0])
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines+markers",
                        name=mid,
                        line={"width": 2},
                        marker={"size": 5},
                    )
                )

            fig.update_layout(
                title="Camera model analysis: angular resolution vs field angle (compare-all)",
                xaxis_title="Field angle (deg)",
                yaxis_title="Angular resolution (deg/px)",
                template="plotly_white",
                legend={"orientation": "v"},
                margin={"l": 60, "r": 20, "t": 60, "b": 50},
            )
        elif stem == "compare_all_field_angle_error.csv":
            # Header: model_id,angle_deg,error_mean_px,error_max_px,samples
            by_model: dict[str, list[tuple[float, float, float]]] = {}
            with open(csv_path, "r", encoding="utf-8") as f:
                rdr = _csv.DictReader(f)
                for row in rdr:
                    mid = (row.get("model_id") or "").strip()
                    if not mid:
                        continue
                    x = float(row.get("angle_deg") or 0.0)
                    y_mean = float(row.get("error_mean_px") or 0.0)
                    y_max = float(row.get("error_max_px") or 0.0)
                    by_model.setdefault(mid, []).append((x, y_mean, y_max))

            fig = go.Figure()
            for mid in sorted(by_model.keys()):
                pts = sorted(by_model[mid], key=lambda t: t[0])
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines",
                        name=mid,
                        line={"width": 2},
                    )
                )

            fig.update_layout(
                title="Camera model analysis: reprojection error vs field angle (compare-all)",
                xaxis_title="Field angle (deg)",
                yaxis_title="Reprojection error (px)",
                template="plotly_white",
                margin={"l": 60, "r": 20, "t": 60, "b": 50},
            )
        elif stem == "compare_all_radius_vs_field_angle.csv":
            # Header: model_id,angle_deg,radius_px
            by_model: dict[str, list[tuple[float, float]]] = {}
            with open(csv_path, "r", encoding="utf-8") as f:
                rdr = _csv.DictReader(f)
                for row in rdr:
                    mid = (row.get("model_id") or "").strip()
                    if not mid:
                        continue
                    x = float(row.get("angle_deg") or 0.0)
                    y = float(row.get("radius_px") or 0.0)
                    by_model.setdefault(mid, []).append((x, y))

            fig = go.Figure()
            for mid in sorted(by_model.keys()):
                pts = sorted(by_model[mid], key=lambda t: t[0])
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines",
                        name=mid,
                        line={"width": 2},
                    )
                )

            fig.update_layout(
                title="Camera model analysis: image radius vs field angle (compare-all)",
                xaxis_title="Field angle (deg)",
                yaxis_title="Image radius (px)",
                template="plotly_white",
                margin={"l": 60, "r": 20, "t": 60, "b": 50},
            )
        elif stem == "pixel_radius_vs_field_angle.csv":
            xs: list[float] = []
            ys_mean: list[float] = []
            # Min/max can be noisy for asymmetric models; plot mean only.
            with open(csv_path, "r", encoding="utf-8") as f:
                rdr = _csv.DictReader(f)
                # Be robust to UTF-8 BOM in the first header (common when CSVs are opened/saved in Excel).
                if rdr.fieldnames:
                    rdr.fieldnames = [
                        fn.lstrip("\ufeff").strip() for fn in rdr.fieldnames
                    ]

                def _f(row: dict[str, str], key: str) -> float:
                    # Try the key as-is and BOM-prefixed variants; fall back to 0.0.
                    v = row.get(key)
                    if v is None:
                        v = row.get("\ufeff" + key)
                    if v is None:
                        return 0.0
                    try:
                        return float(v)
                    except (TypeError, ValueError):
                        return 0.0

                for row in rdr:
                    # Support both schemas:
                    # - pixel_radius_vs_field_angle.csv: angle_deg,radius_mean_px,radius_min_px,radius_max_px,samples
                    # - compare_all_radius_vs_field_angle.csv-like: angle_deg,radius_px
                    x = _f(row, "angle_deg")
                    r_mean = _f(row, "radius_mean_px")
                    r = _f(row, "radius_px")
                    xs.append(x)
                    if r_mean == 0.0 and r != 0.0:
                        ys_mean.append(r)
                    else:
                        ys_mean.append(r_mean)

            # If everything is zero, surface a helpful debug message instead of silently drawing a flat line.
            if xs and max(ys_mean) == 0.0:
                try:
                    with open(csv_path, "r", encoding="utf-8") as f2:
                        first = f2.read(256)
                except Exception:
                    first = ""
                if getattr(self, "_plotly_msg", None) is not None:
                    self._plotly_msg.setText(
                        "Pixel radius plot parsed as all zeros.\n\n"
                        f"File: {csv_path}\n"
                        "This usually means the CSV headers didn't match what the GUI expects.\n"
                        "Expected either:\n"
                        "- angle_deg,radius_mean_px,radius_min_px,radius_max_px[,samples]\n"
                        "- angle_deg,radius_px\n\n"
                        f"First bytes:\n{first}"
                    )
                    self._viz_stack.setCurrentWidget(self._plotly_msg)
                    return
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys_mean,
                    mode="lines+markers",
                    name="Mean",
                    line={"width": 3, "color": "#2563eb"},
                    marker={"size": 5},
                )
            )
            fig.update_layout(
                title="Pixel radius vs field angle",
                xaxis_title="Field angle (deg)",
                yaxis_title="Pixel radius (px)",
                template="plotly_white",
                margin={"l": 60, "r": 20, "t": 60, "b": 50},
            )
        elif stem == "angular_resolution_vs_field_angle.csv":
            with open(csv_path, "r", encoding="utf-8") as f:
                rdr = _csv.DictReader(f)
                xs: list[float] = []
                ys_mean: list[float] = []
                # Plot mean only; min/max can cause misleading scales/spikes.
                for row in rdr:
                    xs.append(float(row.get("angle_deg") or 0.0))
                    ys_mean.append(float(row.get("resolution_mean_deg_per_px") or 0.0))

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys_mean,
                    mode="lines+markers",
                    name="Mean",
                    line={"width": 3, "color": "#d97706"},
                    marker={"size": 5},
                )
            )
            fig.update_layout(
                title="Angular resolution vs field angle",
                xaxis_title="Field angle (deg)",
                yaxis_title="Angular resolution (deg/px)",
                template="plotly_white",
                margin={"l": 60, "r": 20, "t": 60, "b": 50},
            )
        elif stem == "field_angle_error.csv":
            # Header: angle_deg,error_mean_px,error_max_px,samples
            xs: list[float] = []
            mean_y: list[float] = []
            max_y: list[float] = []
            samples: list[int] = []
            with open(csv_path, "r", encoding="utf-8") as f:
                rdr = _csv.DictReader(f)
                for row in rdr:
                    xs.append(float(row.get("angle_deg") or 0.0))
                    mean_y.append(float(row.get("error_mean_px") or 0.0))
                    max_y.append(float(row.get("error_max_px") or 0.0))
                    try:
                        samples.append(int(float(row.get("samples") or 0)))
                    except (TypeError, ValueError):
                        samples.append(0)

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=mean_y,
                    mode="lines+markers",
                    name="Mean error (px)",
                    line={"width": 3, "color": "#16a34a"},
                    marker={"size": 5},
                    customdata=samples,
                    hovertemplate="angle=%{x}°<br>mean=%{y:.3g}px<br>samples=%{customdata}<extra></extra>",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=max_y,
                    mode="lines+markers",
                    name="Max error (px)",
                    line={"width": 2, "color": "#dc2626"},
                    marker={"size": 4},
                    customdata=samples,
                    hovertemplate="angle=%{x}°<br>max=%{y:.3g}px<br>samples=%{customdata}<extra></extra>",
                )
            )
            fig.update_layout(
                title="Reprojection error vs field angle",
                xaxis_title="Field angle (deg)",
                yaxis_title="Reprojection error (px)",
                template="plotly_white",
                legend={"orientation": "h"},
                margin={"l": 60, "r": 20, "t": 60, "b": 50},
            )
        elif stem == "per_frame_counts.csv":
            # Header: frame_id,keypoints_detected,expected,coverage
            frames: list[str] = []
            kp: list[float] = []
            exp: list[float] = []
            cov: list[float] = []
            with open(csv_path, "r", encoding="utf-8") as f:
                rdr = _csv.DictReader(f)
                for row in rdr:
                    frames.append(str(row.get("frame_id") or ""))
                    kp.append(float(row.get("keypoints_detected") or 0.0))
                    exp.append(float(row.get("expected") or 0.0))
                    cov.append(float(row.get("coverage") or 0.0))

            fig = go.Figure()
            fig.add_trace(
                go.Bar(x=frames, y=cov, name="Coverage", marker_color="#2563eb")
            )
            fig.update_layout(
                title="Per-frame detection coverage",
                xaxis_title="Frame",
                yaxis_title="Coverage (detected/expected)",
                template="plotly_white",
                margin={"l": 60, "r": 20, "t": 60, "b": 160},
            )
            fig.update_xaxes(tickangle=-45)
        elif stem == "coverage_points.csv":
            xs: list[float] = []
            ys: list[float] = []
            max_w = 0.0
            max_h = 0.0
            max_x = 0.0
            max_y = 0.0
            with open(csv_path, "r", encoding="utf-8") as f:
                rdr = _csv.DictReader(f)
                for row in rdr:
                    x = float(row.get("x_px") or 0.0)
                    y = float(row.get("y_px") or 0.0)
                    w = float(row.get("image_w") or 0.0)
                    h = float(row.get("image_h") or 0.0)
                    xs.append(x)
                    ys.append(y)
                    max_w = max(max_w, w)
                    max_h = max(max_h, h)
                    max_x = max(max_x, x)
                    max_y = max(max_y, y)

            # Prefer declared image dimensions; fallback to point maxima if missing.
            img_w = max(1.0, max_w if max_w > 0 else (max_x + 1.0))
            img_h = max(1.0, max_h if max_h > 0 else (max_y + 1.0))

            fig = go.Figure()
            # Density view with raw points overlay; useful for spotting under-covered regions.
            # Force binning over the *full image extents* so empty regions are visible across the
            # entire sensor area (rather than auto-ranging to only where points exist).
            nbx = 80
            nby = 80
            # Plotly's built-in "Inferno" maps z=0 to near-black, which makes the whole image look
            # black when coverage is sparse. Use a custom scale that maps 0 to dark gray instead,
            # keeping the image area readable while still emphasizing higher-density regions.
            dark_inferno = [
                (0.00, "#1f2937"),  # dark gray for empty bins
                (0.08, "#3b0f70"),
                (0.18, "#7c1d6f"),
                (0.32, "#b8325a"),
                (0.50, "#e1603a"),
                (0.70, "#f6a330"),
                (1.00, "#fcffa4"),
            ]
            fig.add_trace(
                go.Histogram2d(
                    x=xs,
                    y=ys,
                    colorscale=dark_inferno,
                    autobinx=False,
                    autobiny=False,
                    xbins={"start": 0.0, "end": img_w, "size": img_w / nbx},
                    ybins={"start": 0.0, "end": img_h, "size": img_h / nby},
                    zmin=0,
                    colorbar={"title": "Count"},
                    name="Density",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="markers",
                    marker={"size": 2, "opacity": 0.18, "color": "#7dd3fc"},
                    name="Detected points",
                    hoverinfo="skip",
                )
            )

            # Convex hull coverage ratio (all points) for a quick "how much of the sensor is used?"
            def _convex_hull(
                points: list[tuple[float, float]],
            ) -> list[tuple[float, float]]:
                pts = sorted(set(points))
                if len(pts) <= 1:
                    return pts

                def cross(o, a, b) -> float:
                    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

                lower: list[tuple[float, float]] = []
                for p in pts:
                    while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                        lower.pop()
                    lower.append(p)

                upper: list[tuple[float, float]] = []
                for p in reversed(pts):
                    while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                        upper.pop()
                    upper.append(p)

                return lower[:-1] + upper[:-1]

            def _poly_area(poly: list[tuple[float, float]]) -> float:
                if len(poly) < 3:
                    return 0.0
                a = 0.0
                for i in range(len(poly)):
                    x1, y1 = poly[i]
                    x2, y2 = poly[(i + 1) % len(poly)]
                    a += x1 * y2 - x2 * y1
                return abs(a) * 0.5

            hull = _convex_hull(list(zip(xs, ys)))
            hull_area = _poly_area(hull)
            coverage_ratio = (
                hull_area / (img_w * img_h) if img_w > 0 and img_h > 0 else 0.0
            )
            coverage_pct = max(0.0, min(100.0, coverage_ratio * 100.0))

            # Image boundary rectangle + hull overlay (visual sanity check).
            fig.add_shape(
                type="rect",
                x0=0,
                y0=0,
                x1=img_w,
                y1=img_h,
                line={"color": "#0f172a", "width": 2},
            )
            if len(hull) >= 3:
                hx = [p[0] for p in hull] + [hull[0][0]]
                hy = [p[1] for p in hull] + [hull[0][1]]
                fig.add_trace(
                    go.Scatter(
                        x=hx,
                        y=hy,
                        mode="lines",
                        name="Convex hull",
                        line={"color": "#22c55e", "width": 2},
                    )
                )

            fig.update_layout(
                title=f"Coverage map (detected points across frames) — hull coverage {coverage_pct:.1f}%",
                xaxis_title="X (px)",
                yaxis_title="Y (px, image origin at top-left)",
                template="plotly_white",
                margin={"l": 60, "r": 20, "t": 60, "b": 50},
            )
            # Match image coordinate orientation (y grows downward).
            fig.update_xaxes(range=[0.0, img_w])
            fig.update_yaxes(range=[img_h, 0.0], scaleanchor="x", scaleratio=1)
        else:
            # Unknown CSV.
            if getattr(self, "_plotly_msg", None) is not None:
                self._plotly_msg.setText(f"Unsupported CSV for Plotly: {csv_path.name}")
                self._viz_stack.setCurrentWidget(self._plotly_msg)
            return

        html = fig.to_html(full_html=False, include_plotlyjs="cdn")
        self._plot_web_view.setHtml(html)
        self._viz_stack.setCurrentWidget(self._plot_web_view)

    def _on_viz_selected(
        self, cur: QListWidgetItem | None, _prev: QListWidgetItem | None
    ) -> None:
        if cur is None:
            self._preview.set_image_path(None)
            self._viz_stack.setCurrentWidget(self._preview)
            return

        raw = cur.data(Qt.ItemDataRole.UserRole)
        if not raw:
            self._preview.set_image_path(None)
            self._viz_stack.setCurrentWidget(self._preview)
            return

        p = Path(str(raw))
        if p.suffix.lower() == ".csv":
            self._render_plotly_csv(p)
        else:
            self._preview.set_image_path(p)
            self._viz_stack.setCurrentWidget(self._preview)

    def _save_json_as(self) -> None:
        if not self._workspace:
            return
        src = self._outputs(self._workspace) / "calibration_result.json"
        if not src.is_file():
            QMessageBox.information(self, "Export", "No JSON result yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save JSON", "calibration_result.json", "JSON (*.json)"
        )
        if path:
            shutil.copy2(src, path)

    def _save_eeprom_as(self) -> None:
        if not self._workspace:
            return
        src = self._outputs(self._workspace) / "calibration_eeprom.bin"
        if not src.is_file():
            QMessageBox.information(
                self, "Export", "No EEPROM file (non-converged or missing)."
            )
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save EEPROM", "calibration_eeprom.bin", "Binary (*.bin)"
        )
        if path:
            shutil.copy2(src, path)

    def _open_outputs_folder(self) -> None:
        if not self._workspace:
            return
        out = self._outputs(self._workspace)
        if out.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out.resolve())))


def main() -> None:
    import sys

    app = QApplication(sys.argv)
    configure_application(app)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())

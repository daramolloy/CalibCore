"""Application-wide Qt stylesheet with dark/light themes."""

from __future__ import annotations

DARK_COLORS = {
    "bg": "#0b1118",
    "bg_alt": "#0f1722",
    "panel": "#141f2d",
    "panel_alt": "#182537",
    "surface": "#1d2c40",
    "border": "#2b3d57",
    "border_soft": "#22324a",
    "text": "#e6edf7",
    "text_muted": "#93a7c2",
    "accent": "#60a5fa",
    "accent_2": "#38bdf8",
    "accent_hover": "#93c5fd",
    "danger": "#f87171",
    "focus": "#22d3ee",
}

LIGHT_COLORS = {
    "bg": "#f3f6fb",
    "bg_alt": "#e9eef7",
    "panel": "#ffffff",
    "panel_alt": "#f8fafc",
    "surface": "#eef3fa",
    "border": "#c9d3e3",
    "border_soft": "#d8e0ec",
    "text": "#0f172a",
    "text_muted": "#475569",
    "accent": "#2563eb",
    "accent_2": "#0ea5e9",
    "accent_hover": "#1d4ed8",
    "danger": "#dc2626",
    "focus": "#0891b2",
}


def _palette(theme: str) -> dict[str, str]:
    return LIGHT_COLORS if theme == "light" else DARK_COLORS


def application_stylesheet(theme: str = "dark") -> str:
    c = _palette(theme)
    return f"""
    QMainWindow, QWidget {{
        background-color: {c["bg"]};
        color: {c["text"]};
    }}

    QFrame#headerBar {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
            stop:0 #0f1c2e, stop:0.5 #142742, stop:1 #102035);
        border: none;
        border-bottom: 1px solid {c["border_soft"]};
        border-radius: 0px;
        padding: 16px 20px;
        min-height: 60px;
    }}

    QLabel#headerTitle {{
        font-size: 22px;
        font-weight: 700;
        color: {c["text"]};
        letter-spacing: -0.2px;
        background: transparent;
        border: none;
    }}

    QLabel#headerThemeLabel {{
        background: transparent;
        border: none;
        color: {c["text_muted"]};
        font-size: 12px;
    }}

    QLabel#headerSubtitle {{
        font-size: 12px;
        color: {c["text_muted"]};
        margin-top: 1px;
    }}

    QLabel#binaryStatus {{
        font-size: 12px;
        color: {c["text_muted"]};
        padding: 8px 12px;
        background-color: {c["panel_alt"]};
        border: 1px solid {c["border_soft"]};
        border-radius: 10px;
    }}

    QGroupBox {{
        font-weight: 600;
        font-size: 12px;
        color: {c["accent_hover"]};
        border: 1px solid {c["border"]};
        border-radius: 12px;
        margin-top: 10px;
        padding: 18px 14px 14px 14px;
        background-color: {c["panel"]};
    }}

    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 12px;
        padding: 0 8px;
        background-color: {c["panel"]};
    }}

    QPlainTextEdit, QTextBrowser {{
        background-color: {c["panel_alt"]};
        color: {c["text"]};
        border: 1px solid {c["border"]};
        border-radius: 10px;
        padding: 8px 10px;
        selection-background-color: {c["accent"]};
    }}

    QPlainTextEdit#logPane {{
        font-family: "JetBrains Mono", "Fira Code", "Consolas", "Monaco", monospace;
        font-size: 12px;
        background-color: #0a1018;
        color: #ccd6e3;
        border: 1px solid {c["border_soft"]};
        border-radius: 10px;
    }}

    QListWidget {{
        background-color: {c["panel_alt"]};
        color: {c["text"]};
        border: 1px solid {c["border"]};
        border-radius: 10px;
        padding: 4px;
        outline: none;
    }}

    QListWidget::item {{
        padding: 8px 10px;
        border-radius: 8px;
    }}

    QListWidget::item:selected {{
        background-color: #1f3b5f;
        color: #dbeafe;
        border: 1px solid #335b8f;
    }}

    QListWidget::item:hover:!selected {{
        background-color: #21344b;
    }}

    QPushButton {{
        background-color: {c["panel_alt"]};
        color: {c["text"]};
        border: 1px solid {c["border"]};
        border-radius: 10px;
        padding: 8px 16px;
        min-height: 20px;
        font-weight: 500;
    }}

    QPushButton:hover {{
        background-color: #243953;
        border-color: {c["text_muted"]};
    }}

    QPushButton:pressed {{
        background-color: #1b2b40;
    }}

    QPushButton:disabled {{
        color: #5f748f;
        border-color: #2c3e56;
        background-color: #162334;
    }}

    QPushButton#primaryButton {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
            stop:0 {c["accent"]}, stop:1 {c["accent_2"]});
        color: #041321;
        border: 1px solid #5aa1ef;
        font-weight: 700;
    }}

    QPushButton#primaryButton:hover {{
        background-color: {c["accent_hover"]};
        border-color: #b6d8ff;
    }}

    QPushButton#dangerButton {{
        background-color: #3a1013;
        color: {c["danger"]};
        border: 1px solid #7c252c;
    }}

    QPushButton#dangerButton:hover {{
        background-color: #7f1d24;
        color: #ffe4e6;
    }}

    QPushButton#dangerButton:disabled {{
        background-color: #1b2737;
        color: #60738b;
        border-color: #2f4157;
    }}

    QCheckBox {{
        color: {c["text"]};
        spacing: 8px;
    }}

    QCheckBox::indicator {{
        width: 18px;
        height: 18px;
        border-radius: 4px;
        border: 1px solid {c["border"]};
        background-color: {c["panel_alt"]};
    }}

    QCheckBox::indicator:checked {{
        background-color: {c["accent"]};
        border-color: #5aa1ef;
    }}

    QProgressBar {{
        border: 1px solid {c["border"]};
        border-radius: 8px;
        background-color: {c["panel_alt"]};
        text-align: center;
        color: {c["text_muted"]};
        min-height: 16px;
    }}

    QProgressBar::chunk {{
        background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
            stop:0 {c["accent"]}, stop:1 {c["accent_2"]});
        border-radius: 7px;
    }}

    QTabWidget::pane {{
        border: 1px solid {c["border"]};
        border-radius: 12px;
        top: -1px;
        background-color: {c["panel"]};
        padding: 4px;
    }}

    QTabBar::tab {{
        background-color: {c["panel_alt"]};
        color: {c["text_muted"]};
        border: 1px solid {c["border_soft"]};
        border-bottom: none;
        border-top-left-radius: 10px;
        border-top-right-radius: 10px;
        padding: 10px 18px;
        margin-right: 4px;
        font-weight: 500;
    }}

    QTabBar::tab:selected {{
        background-color: {c["panel"]};
        color: {c["accent_hover"]};
        border-color: {c["border"]};
        border-bottom-color: {c["panel"]};
    }}

    QTabBar::tab:hover:!selected {{
        background-color: #243953;
        color: {c["text"]};
    }}

    QTableWidget {{
        background-color: {c["panel_alt"]};
        alternate-background-color: #1a293b;
        color: {c["text"]};
        gridline-color: {c["border_soft"]};
        border: 1px solid {c["border"]};
        border-radius: 10px;
    }}

    QTableWidget::item:selected {{
        background-color: #22446a;
        color: #e6f2ff;
    }}

    QHeaderView::section {{
        background-color: #1a2a3d;
        color: {c["text_muted"]};
        padding: 8px;
        border: none;
        border-bottom: 1px solid {c["border"]};
        font-weight: 600;
        font-size: 11px;
    }}

    QSplitter::handle {{
        background-color: {c["border_soft"]};
        width: 3px;
    }}

    QSplitter::handle:hover {{
        background-color: {c["accent"]};
    }}

    QMenuBar {{
        background-color: {c["panel"]};
        color: {c["text"]};
        border-bottom: 1px solid {c["border_soft"]};
        padding: 4px 8px;
    }}

    QMenuBar::item:selected {{
        background-color: {c["panel_alt"]};
        border-radius: 6px;
    }}

    QMenu {{
        background-color: {c["panel_alt"]};
        color: {c["text"]};
        border: 1px solid {c["border"]};
        border-radius: 8px;
        padding: 4px;
    }}

    QMenu::item:selected {{
        background-color: #22446a;
        color: #e6f2ff;
    }}

    QMessageBox {{
        background-color: {c["panel"]};
    }}

    QMessageBox QLabel {{
        color: {c["text"]};
    }}

    QToolTip {{
        background-color: #1a2a3d;
        color: {c["text"]};
        border: 1px solid {c["border"]};
        padding: 6px 10px;
        border-radius: 6px;
    }}

    QGraphicsView#imagePreview {{
        background-color: #0a0e12;
        border: 1px solid {c["border"]};
        border-radius: 10px;
    }}

    QGraphicsView#imagePreview QLabel {{
        color: {c["text_muted"]};
        font-size: 13px;
    }}
    """


def configure_application(app) -> None:
    """Apply Fusion style + global stylesheet for a consistent look on Linux/Windows/macOS."""
    from PySide6.QtWidgets import QStyleFactory

    if "Fusion" in QStyleFactory.keys():
        app.setStyle("Fusion")
    app.setStyleSheet(application_stylesheet("dark"))
    f = app.font()
    f.setPointSize(10)
    app.setFont(f)


def apply_theme(app, theme: str) -> None:
    """Apply runtime theme switch: `dark` or `light`."""
    app.setStyleSheet(application_stylesheet("light" if theme == "light" else "dark"))

# -*- mode: python ; coding: utf-8 -*-
# PyInstaller onedir spec for the PySide6 GUI (recommended for Qt plugins).
# From repo root, after: pip install -e ".[gui]"
#
#   pyinstaller --clean --noconfirm gui/pyinstaller.spec
#
# Ship the output `dist/calibcore-gui/` folder as a zip alongside CalibCore.exe (+ DLLs).
# (Analysis, EXE, COLLECT, PYZ are injected by PyInstaller when loading this file.)

from pathlib import Path

spec_dir = Path(SPEC).resolve().parent
entry = spec_dir / "calibcore_gui" / "__main__.py"

a = Analysis(
    [str(entry)],
    pathex=[str(spec_dir)],
    binaries=[],
    datas=[],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=None)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="calibcore-gui",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="calibcore-gui",
)

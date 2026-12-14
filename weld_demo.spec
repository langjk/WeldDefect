# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path


project_dir = Path(SPECPATH)

a = Analysis(
    [str(project_dir / "weld_demo.py")],
    pathex=[str(project_dir)],
    binaries=[],
    datas=[
        (str(project_dir / "weld_seg_unetpp.pth"), "."),
        (str(project_dir / "WeldDemo_README.md"), "."),
    ],
    hiddenimports=[
        "matplotlib.backends.backend_qt5agg",
        "monai.networks.nets.basic_unetplusplus",
        "monai.networks.nets.unet",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "IPython",
        "jupyter",
        "notebook",
        "pandas",
        "pytest",
        "tkinter",
        "torchaudio",
        "torchvision",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="WeldDefectDemo",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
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
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="WeldDefectDemo",
)

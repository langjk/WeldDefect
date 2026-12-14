# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path


project_dir = Path(SPECPATH)

a = Analysis(
    [str(project_dir / "needle_demo.py")],
    pathex=[str(project_dir)],
    binaries=[],
    datas=[
        (str(project_dir / "NeedleDemo_README.md"), "."),
    ],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "torch",
        "torchvision",
        "torchaudio",
        "monai",
        "matplotlib",
        "scipy",
        "skimage",
        "pandas",
        "IPython",
        "jupyter",
        "notebook",
        "pytest",
        "tkinter",
    ],
    noarchive=False,
    optimize=0,
)

# 纯 QWidget 界面、只读图像：去掉用不到的大文件（软件 OpenGL、QML、FFmpeg 视频解码、翻译）
_drop = (
    "opengl32sw.dll", "d3dcompiler_47.dll", "libglesv2.dll", "libegl.dll",
    "qt5quick.dll", "qt5qml.dll", "qt5qmlmodels.dll", "qt5websockets.dll", "qt5dbus.dll",
    "opencv_videoio_ffmpeg",
)


def _keep(entry):
    dest = entry[0].replace("\\", "/").lower()
    name = dest.rsplit("/", 1)[-1]
    if "/translations/" in dest:
        return False
    return not any(name.startswith(d) for d in _drop)


a.binaries = [e for e in a.binaries if _keep(e)]
a.datas = [e for e in a.datas if _keep(e)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="NeedleDefectDemo",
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
    name="NeedleDefectDemo",
)

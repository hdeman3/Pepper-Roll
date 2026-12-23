#!/usr/bin/env python3
"""Build the standalone single-file infer.exe (Windows, DirectML).

Usage:
    .venv\\Scripts\\python.exe packaging\\build_infer_exe.py

Output: dist/infer.exe
Requires: pyinstaller, numpy, av, onnxruntime-directml installed in the active env.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def resolve_icon(root: Path, work: Path) -> Path | None:
    """Return an .ico for the exe: convert icon.png when Pillow is available, else use prebuilt .ico."""
    png = root / "icon.png"
    ico = root / "packaging" / "icon.ico"
    if png.is_file():
        try:
            from PIL import Image

            work.mkdir(parents=True, exist_ok=True)
            converted = work / "icon.ico"
            img = Image.open(png).convert("RGBA")
            w, h = img.size
            side = max(w, h)
            if w != h:
                canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
                canvas.paste(img, ((side - w) // 2, (side - h) // 2))
                img = canvas
            img.save(
                converted,
                format="ICO",
                sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
            )
            return converted
        except ImportError:
            pass
    if ico.is_file():
        return ico
    print("[build] no icon.png + Pillow and no packaging/icon.ico; building without icon", file=sys.stderr)
    return None


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    out_dist = root / "dist"
    work = root / "build" / "pyinstaller"
    specdir = root / "build" / "pyinstaller-spec"
    icon = resolve_icon(root, work)
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--console",
        "--name",
        "infer",
        "--distpath",
        str(out_dist),
        "--workpath",
        str(work),
        "--specpath",
        str(specdir),
        "--paths",
        str(root),
        "--add-data",
        f"{root / 'haas_runtime' / 'ondevice'}{os.pathsep}haas_runtime/ondevice",
        "--collect-all",
        "onnxruntime",
        "--collect-all",
        "av",
        str(root / "infer.py"),
    ]
    if icon is not None:
        cmd.extend(["--icon", str(icon)])
    print(" ".join(cmd))
    return subprocess.call(cmd, cwd=str(root))


if __name__ == "__main__":
    raise SystemExit(main())

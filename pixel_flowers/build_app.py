"""Build the standalone app for this OS with PyInstaller, then check that the build actually runs.

    python build_app.py                 # dist/PixelFlowers/ + an archive, after --selftest passes on the build:
                                        #   Windows: PixelFlowers-windows-x86_64.zip, Linux/macOS: .tar.gz
    python build_app.py --pack-weights  # only zip weights/ into dist/pixel-flowers-weights.zip (for a GitHub release)

Use a clean venv with only requirements-build.txt installed (no torch): PyInstaller bundles whatever
it finds imported, and the point of the ONNX runtime is a ~100 MB app instead of a ~4 GB one.
PyInstaller can't cross-compile, so Windows builds come from a Windows machine or the GitHub
Actions workflow (.github/workflows/build-app.yml), which runs this script on both OSes.
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST = HERE / "dist"
WEIGHTS = HERE / "weights"
NAME = "PixelFlowers"
# Never bundle these, even if they're installed: the app doesn't use them, and torch alone is gigabytes
EXCLUDE = ["torch", "torchvision", "scipy", "cv2", "matplotlib", "pandas", "transformers", "open_clip", "rembg", "timm",
           "IPython", "onnx", "sympy"]


def zip_dir(src, zip_path, arcroot):
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path in sorted(src.rglob("*")):
            if path.is_file():
                z.write(path, Path(arcroot) / path.relative_to(src))
    print(f"wrote {zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB)")


def pack_weights():
    if not (WEIGHTS / "generator.onnx").exists():
        raise SystemExit(f"no weights in {WEIGHTS}: run export_onnx.py")
    DIST.mkdir(exist_ok=True)
    zip_dir(WEIGHTS, DIST / "pixel-flowers-weights.zip", "weights")


def needed_libs(path):
    """Sonames a Linux binary links against (readelf, so the system's copies don't confuse it)."""
    out = subprocess.run(["readelf", "-d", str(path)], capture_output=True, text=True).stdout
    return {line.split("[")[1].split("]")[0] for line in out.splitlines() if "(NEEDED)" in line}


def prune_linux(bundle):
    """Linux only. PyInstaller copies the Tcl library folder of the Python it runs on; on a distro Python
    (e.g. Arch's Tcl) that includes Graphviz's Tcl plugins, which drag in cairo, pango, gd, heif and video
    codecs (~60 MB). Delete them, then every top-level library nothing left in the bundle links against.
    The selftest afterwards imports tkinter, so a library that was needed after all makes it fail."""
    internal = bundle / "_internal"
    shutil.rmtree(internal / "_tcl_data" / "graphviz", ignore_errors=True)
    top = {p.name: p for p in internal.iterdir() if p.is_file() and ".so" in p.name}
    roots = [bundle / NAME] + [p for p in internal.rglob("*") if p.is_file() and ".so" in p.name and p.parent != internal]
    needed, todo = set(), [r for r in roots]
    while todo:
        for name in needed_libs(todo.pop()):
            if name not in needed:
                needed.add(name)
                if name in top:
                    todo.append(top[name])
    removed = [p for name, p in top.items() if name not in needed and not name.startswith("libpython")]
    for p in removed:
        p.unlink()
    print(f"pruned {len(removed)} unused libraries: {' '.join(sorted(p.name for p in removed))}")


INSTALL_SH = """#!/bin/sh
# Adds Pixel Flowers to your application menu (no root needed). Run it from the extracted folder:
#     ./install.sh            (./install.sh --remove to take the menu entry away again)
# The app runs from wherever this folder is: move the folder first, then run install.sh.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ENTRY="$APPS/pixel-flowers.desktop"
if [ "$1" = "--remove" ]; then rm -f "$ENTRY"; echo "removed $ENTRY"; exit 0; fi
mkdir -p "$APPS"
cat > "$ENTRY" <<EOF
[Desktop Entry]
Type=Application
Name=Pixel Flowers
Comment=Generate pixel-art flowers, bouquets and fields
Exec="$HERE/PixelFlowers"
Icon=$HERE/_internal/assets/icon.png
Terminal=false
Categories=Graphics;
StartupWMClass=pixel-flowers
EOF
chmod +x "$ENTRY"
echo "added $ENTRY: Pixel Flowers is in your application menu"
"""  # written into the Linux build


def build():
    import PyInstaller.__main__
    if not (WEIGHTS / "generator.onnx").exists():
        raise SystemExit(f"no weights in {WEIGHTS}: run export_onnx.py (or unzip the release's weights zip there)")
    sep = os.pathsep  # --add-data uses ; on Windows and : elsewhere
    args = ["app.py", "--name", NAME, "--onedir", "--windowed", "--noconfirm", "--clean",
            "--icon", str(HERE / "assets" / "icon.png"),  # PyInstaller converts it to .ico on Windows (needs Pillow)
            "--add-data", f"{WEIGHTS}{sep}weights",
            "--add-data", f"{HERE / 'assets' / 'backgrounds'}{sep}assets/backgrounds",
            "--add-data", f"{HERE / 'assets' / 'icon.png'}{sep}assets",
            "--add-data", f"{HERE / 'assets' / 'CREDITS.md'}{sep}assets",
            "--collect-data", "sv_ttk",
            # ImageTk imports this lazily, so PyInstaller misses it: without it the window stays empty
            # ("No module named 'PIL._tkinter_finder'") while --selftest without a window still passes
            "--hidden-import", "PIL._tkinter_finder",
            "--distpath", str(DIST), "--workpath", str(HERE / "build"), "--specpath", str(HERE / "build")]
    for module in EXCLUDE:
        args += ["--exclude-module", module]
    if sys.platform.startswith("linux"):
        args.append("--strip")  # debug symbols: a pyenv-built libpython alone is 31 MB with them, ~4 MB without
    PyInstaller.__main__.run(args)
    if sys.platform.startswith("linux"):
        prune_linux(DIST / NAME)

    exe = DIST / NAME / (NAME + (".exe" if sys.platform == "win32" else ""))
    print(f"\nselftest: {exe} --selftest")
    env = dict(os.environ, PIXEL_FLOWERS_WEIGHTS="")  # make sure it uses the bundled weights
    log = Path(tempfile.gettempdir()) / "pixel_flowers_selftest.log"  # where a windowed build writes (app.SELFTEST_LOG)
    log.unlink(missing_ok=True)
    result = subprocess.run([str(exe), "--selftest"], env=env, capture_output=True, text=True, timeout=600)
    print(result.stdout + result.stderr + (log.read_text() if log.exists() else ""))
    if result.returncode != 0:
        raise SystemExit(f"the built app failed its selftest (exit code {result.returncode})")

    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    machine = platform.machine().lower().replace("amd64", "x86_64")
    if system == "windows":
        zip_dir(DIST / NAME, DIST / f"{NAME}-{system}-{machine}.zip", NAME)
    else:
        if system == "linux":
            install = DIST / NAME / "install.sh"
            install.write_text(INSTALL_SH)
            install.chmod(0o755)
        # macOS: ship the .app bundle PyInstaller makes next to the folder (unsigned: right-click -> Open)
        src = DIST / f"{NAME}.app" if system == "macos" and (DIST / f"{NAME}.app").exists() else DIST / NAME
        # tar keeps the executable bit and symlinks; a zip only does with some unzip tools
        archive = DIST / f"{NAME}-{system}-{machine}.tar.gz"
        with tarfile.open(archive, "w:gz", compresslevel=9) as tar:
            tar.add(src, arcname=src.name)
        print(f"wrote {archive} ({archive.stat().st_size / 1e6:.0f} MB)")
    size = sum(p.stat().st_size for p in (DIST / NAME).rglob("*") if p.is_file())
    print(f"{DIST / NAME}: {size / 1e6:.0f} MB unpacked")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack-weights", action="store_true")
    args = parser.parse_args()
    os.chdir(HERE)
    if args.pack_weights:
        return pack_weights()
    shutil.rmtree(DIST / NAME, ignore_errors=True)
    shutil.rmtree(DIST / f"{NAME}.app", ignore_errors=True)
    build()


if __name__ == "__main__":
    main()

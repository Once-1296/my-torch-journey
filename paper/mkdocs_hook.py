"""MkDocs hook (mkdocs.yml -> hooks): publish the paper PDF with the site, at assets/pixel-flowers-paper.pdf.

The PDF lives in paper/ next to its LaTeX source, so docs/ doesn't keep a second copy of it. Adding it as a
generated file (instead of copying it after the build) lets `mkdocs build --strict` check links to it.
"""
from pathlib import Path

from mkdocs.structure.files import File

PDF = Path(__file__).resolve().parent / "pixel-flowers-paper.pdf"


def on_files(files, config, **kwargs):
    if PDF.exists():
        files.append(File.generated(config, f"assets/{PDF.name}", abs_src_path=str(PDF)))
    return files

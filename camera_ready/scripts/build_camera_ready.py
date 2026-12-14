"""Build isolated IEEE sources from scratch and check local PDF properties."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)


def run(command: list[str], directory: Path, log_name: str) -> str:
    """Run one build/check command and retain its output for inspection."""
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True, errors="replace")
    (directory / log_name).write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {command}; see {directory / log_name}")
    return result.stdout


def main() -> None:
    """Compile both documents in a new directory without old auxiliary files."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    for tool in ["pdflatex", "bibtex", "pdfinfo", "pdffonts", "pdftotext", "pdftoppm"]:
        if shutil.which(tool) is None:
            raise RuntimeError(f"Required executable unavailable: {tool}")
    build_root = OUT / "build"
    build_root.mkdir(exist_ok=True)
    build = Path(tempfile.mkdtemp(prefix="clean-", dir=build_root))
    for name in ["paper_camera_ready.tex", "supplementary_material.tex", "references.bib"]:
        shutil.copy2(OUT / name, build / name)
    shutil.copytree(OUT / "figures", build / "figures")
    checks = {}
    for stem in ["paper_camera_ready", "supplementary_material"]:
        command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error", stem + ".tex"]
        run(command, build, stem + ".pass1.txt")
        if stem == "paper_camera_ready":
            run(["bibtex", stem], build, stem + ".bibtex.txt")
        run(command, build, stem + ".pass2.txt")
        run(command, build, stem + ".pass3.txt")
        log = (build / (stem + ".log")).read_text(encoding="utf-8", errors="replace")
        fatal = re.findall(r".*(?:Overfull|Missing character|undefined|multiply defined|Rerun to get|called balance in second column).*", log)
        assert not fatal, f"Unresolved LaTeX warning: {fatal}"
        font_text = run(["pdffonts", stem + ".pdf"], build, stem + ".fonts.txt")
        font_rows = [line.split() for line in font_text.splitlines()[2:] if line.strip()]
        assert font_rows and all(row[-5] == "yes" for row in font_rows), "Unembedded font"
        assert "Type 3" not in font_text, "Type 3 font found"
        info = run(["pdfinfo", stem + ".pdf"], build, stem + ".pdfinfo.txt")
        assert "PDF version:     1.6" in info
        fields = dict(re.findall(r"^([^:\n]+):\s*(.*?)\s*$", info, flags=re.M))
        pages = int(fields["Pages"])
        assert fields["Encrypted"] == "no"
        assert "A4" in fields["Page size"]
        assert stem != "paper_camera_ready" or pages <= 6
        text = run(["pdftotext", "-layout", stem + ".pdf", "-"], build, stem + ".extracted.txt")
        assert "Corresponding author: Dung T. Cao" in text
        assert not re.search(r"\[\?\]|\bTODO\b|\bTBD\b|placeholder", text, re.I)
        preview_dir = OUT / "audit/final_previews"
        preview_dir.mkdir(exist_ok=True)
        run(["pdftoppm", "-scale-to", "1600", "-png", stem + ".pdf", str(preview_dir / stem)],
            build, stem + ".render.txt")
        urls = run(["pdfinfo", "-url", stem + ".pdf"], build, stem + ".urls.txt")
        checks[stem] = {"pages": pages, "a4": True, "pdf_version": "1.6", "fonts_embedded": True,
                        "type3_fonts": False, "unresolved_references": False, "overfull_boxes": False,
                        "searchable": True, "encrypted": False,
                        "metadata": {key: fields.get(key, "") for key in ["Title", "Author", "Creator", "Producer"]},
                        "url_annotations": urls.strip()}
        shutil.copy2(build / (stem + ".pdf"), OUT / (stem + ".pdf"))
        LOGGER.info("%s: %s pages; local structural checks passed", stem, checks[stem]["pages"])
    summary = {"clean_build_directory": str(build.relative_to(OUT)), "documents": checks,
               "visual_review": "Required separately; see audit/final_previews", "pdf_express_certified": False}
    (OUT / "audit/build_qa.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info("Clean build retained at %s", build)


if __name__ == "__main__":
    main()

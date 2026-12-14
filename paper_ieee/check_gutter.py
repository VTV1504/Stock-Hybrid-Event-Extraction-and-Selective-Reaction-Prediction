"""Rebuild the canonical IEEE paper and measure the page-five gutter locally."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

PAPER = Path(__file__).resolve().parent
AUDIT = PAPER / "layout_audit"
STEM = "event_stock_reaction_ieee"
NS = {"x": "http://www.w3.org/1999/xhtml"}


def run(args: list[str], cwd: Path, log: Path | None = None) -> bytes:
    """Execute a local build/inspection command, retaining diagnostics."""
    result = subprocess.run(args, cwd=cwd, capture_output=True)
    if log:
        log.write_bytes(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"Command failed: {args}; see {log}")
    return result.stdout


def sha(path: Path) -> str:
    """Return a file digest for preservation and release checks."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def words(pdf: Path, output: Path) -> list[list[dict]]:
    """Read Poppler word boxes in PDF points (72 per inch), page by page."""
    xml = run(["pdftotext", "-bbox-layout", str(pdf), "-"], PAPER)
    output.write_bytes(xml)
    root = ET.fromstring(xml)
    return [[{**{k: float(v) for k, v in word.attrib.items()}, "text": word.text or ""}
             for word in page.findall(".//x:word", NS)] for page in root.findall(".//x:page", NS)]


def gap(items: list[dict]) -> dict:
    """Measure conservative horizontal projections, not same-line distances."""
    middle = 595.276 / 2
    left = max((w for w in items if w["xMax"] <= middle), key=lambda w: w["xMax"])
    right = min((w for w in items if w["xMin"] >= middle), key=lambda w: w["xMin"])
    return {"left_witness": left, "right_witness": right,
            "gap_bp": right["xMin"] - left["xMax"],
            "gap_inches": (right["xMin"] - left["xMax"]) / 72}


def page_five_metrics(items: list[dict], png: Path) -> dict:
    """Check panel/body ink; the intentional full-width caption is separate."""
    # Figure 4 is a double-column float. Its single, spanning caption is not
    # two-column body content and must not be treated as a gutter violation.
    eligible = [w for w in items if w["yMax"] < 210 or w["yMin"] > 245]
    body = [w for w in items if w["yMin"] > 245]
    ink = np.array(Image.open(png).convert("L")) < 180
    scale = 300 / 72
    ys = np.arange(ink.shape[0]) / scale
    ink = ink[(ys < 210) | (ys > 245)]
    projection = ink.any(axis=0)
    center = round(595.276 / 2 * scale)
    low, high = round((595.276 / 2 - 30) * scale), round((595.276 / 2 + 30) * scale)
    left = np.flatnonzero(projection[low:center])[-1] + low
    right = np.flatnonzero(projection[center:high])[0] + center
    # Count only fully blank pixels between occupied pixels, conservatively.
    blank = int(right - left - 1)
    return {"panel_and_body_word_projection": gap(eligible), "body_word_projection": gap(body),
            "raster_blank_pixels_300dpi": blank, "raster_gap_inches": blank / 300,
            "raster_threshold": 180, "excluded_spanning_caption_y_bp": [210, 245]}


def main() -> None:
    """Compile in isolation, instrument table widths, and publish checked PDF."""
    AUDIT.mkdir(exist_ok=True)
    before = AUDIT / "before" / f"{STEM}.pdf"
    assert before.exists(), "Preserve the submitted PDF before running this audit"
    old_source = (AUDIT / "before" / f"{STEM}.tex").read_text(encoding="utf-8")
    source = (PAPER / f"{STEM}.tex").read_text(encoding="utf-8")
    # Only Figure 4's placement may change; numerical text, citations and tables
    # are protected by this exact source comparison.
    original = r"\includegraphics[width=0.96\textwidth]{figures/rolling_origin_tplus3.pdf}"
    replacement = (
        "% Shift the unchanged full-width graphic 5.5bp left to align its panel gap\n"
        "% with the text gutter; retain the original scale and positive outer padding.\n"
        r"\makebox[\textwidth][l]{\hspace*{\dimexpr0.02\textwidth-5.5bp\relax}" + original + "}")
    assert old_source.replace(original, replacement) == source, "Unexpected scientific/source change"
    build = Path(tempfile.mkdtemp(prefix="build-", dir=AUDIT))
    for name in [f"{STEM}.tex", "references.bib"]:
        shutil.copy2(PAPER / name, build / name)
    shutil.copytree(PAPER / "figures", build / "figures")
    command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error", f"{STEM}.tex"]
    run(command, build, build / "pass1.txt")
    run(["bibtex", STEM], build, build / "bibtex.txt")
    run(command, build, build / "pass2.txt")
    run(command, build, build / "pass3.txt")
    log = (build / f"{STEM}.log").read_text(errors="replace")
    assert not re.search(r"Overfull|Missing character|undefined|Rerun to get|multiply defined|Label\(s\) may have changed", log)

    # Measure natural tabular widths without modifying the published source.
    probe = source.replace(r"\begin{document}", r"\newsavebox{\auditbox}" + "\n" +
        r"\AtBeginDocument{\typeout{AUDIT-DIMS column=\the\columnwidth;sep=\the\columnsep;text=\the\textwidth}}" + "\n" + r"\begin{document}")
    count = 0
    def instrument(match: re.Match) -> str:
        nonlocal count
        count += 1
        return (r"\sbox{\auditbox}{" + match.group() + "}\n" +
            rf"\typeout{{AUDIT-TABLE-{count}:\the\wd\auditbox;local=\the\linewidth}}" + "\n" + r"\usebox{\auditbox}")
    probe = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", instrument, probe, flags=re.S)
    (build / "width_probe.tex").write_text(probe, encoding="utf-8")
    shutil.copy2(build / f"{STEM}.bbl", build / "width_probe.bbl")
    run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "width_probe.tex"], build, build / "width_probe.txt")
    probe_log = (build / "width_probe.log").read_text(errors="replace")
    measurements = re.findall(r"AUDIT-TABLE-(\d+):([\d.]+)pt;local=([\d.]+)pt", probe_log)
    assert len(measurements) == 4 and all(float(w) <= float(bound) for _, w, bound in measurements)

    pdf = build / f"{STEM}.pdf"
    info = run(["pdfinfo", str(pdf)], PAPER, AUDIT / "pdfinfo.txt").decode(errors="replace")
    fonts = run(["pdffonts", str(pdf)], PAPER, AUDIT / "pdffonts.txt").decode(errors="replace")
    assert re.search(r"Pages:\s+6\b", info) and "A4" in info and "PDF version:     1.6" in info
    assert "Type 3" not in fonts
    assert all(row.split()[-5] == "yes" for row in fonts.splitlines()[2:] if row.strip())
    old_words = words(before, AUDIT / "before_bbox.html")
    new_words = words(pdf, AUDIT / "after_bbox.html")
    assert len(old_words) == len(new_words) == 6
    for old, new in zip(old_words, new_words):
        assert Counter(w["text"] for w in old) == Counter(w["text"] for w in new), "Visible text changed"
    results = {}
    for name, path, page in [("before", before, old_words[4]), ("after", pdf, new_words[4])]:
        prefix = AUDIT / f"{name}_page5"
        run(["pdftoppm", "-f", "5", "-l", "5", "-singlefile", "-r", "300", "-png", str(path), str(prefix)], PAPER, AUDIT / f"{name}_render.txt")
        results[name] = page_five_metrics(page, prefix.with_suffix(".png"))
    assert results["after"]["panel_and_body_word_projection"]["gap_inches"] > .14
    assert results["after"]["raster_gap_inches"] > .12
    results["tables"] = [{"table": int(n), "width_tex_pt": float(w), "available_tex_pt": float(bound)} for n, w, bound in measurements]
    results["template_dimensions"] = re.search(r"AUDIT-DIMS[^\n]+", probe_log).group()
    results["build_directory"] = str(build.relative_to(PAPER))
    results["before_pdf_sha256"] = sha(before)
    results["after_pdf_sha256"] = sha(pdf)
    results["figure4_sha256"] = sha(PAPER / "figures/rolling_origin_tplus3.pdf")
    results["source_change_limited_to_figure4_placement"] = True
    results["word_counts_unchanged_each_page"] = True
    results["pdf_express_certified"] = False
    results["underfull_notices"] = re.findall(r"Underfull[^\n]+", log)
    (AUDIT / "gutter_measurements.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for suffix in [".pdf", ".aux", ".bbl", ".blg", ".log"]:
        shutil.copy2(build / (STEM + suffix), PAPER / (STEM + suffix))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

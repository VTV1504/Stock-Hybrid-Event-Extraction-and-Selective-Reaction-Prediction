"""Publish audited camera-ready files to the user's canonical IEEE directory."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "camera_ready"
DEST = ROOT / "paper_ieee"


def digest(path: Path) -> str:
    """Return a file's SHA-256 without changing it."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    """Preserve original files, then mechanically copy verified final sources."""
    with (OUT / "audit/original_artifact_inventory.csv").open(newline="", encoding="utf-8") as stream:
        originals = [row for row in csv.DictReader(stream) if row["path"].startswith("paper_ieee/")]
    for row in originals:
        source = ROOT / row["path"]
        archived = OUT / "accepted_snapshot" / source.relative_to(DEST)
        if not archived.exists():
            assert digest(source) == row["sha256"], f"Original changed before preservation: {source}"
            archived.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, archived)
        assert digest(archived) == row["sha256"], f"Original snapshot mismatch: {archived}"
    pairs = [(OUT / "paper_camera_ready.tex", DEST / "event_stock_reaction_ieee.tex"),
             (OUT / "paper_camera_ready.pdf", DEST / "event_stock_reaction_ieee.pdf")]
    pairs += [(OUT / name, DEST / name) for name in
              ["references.bib", "supplementary_material.tex", "supplementary_material.pdf", "generate_paper_figures.py"]]
    build = json.loads((OUT / "audit/build_qa.json").read_text(encoding="utf-8"))["clean_build_directory"]
    bibliography = (OUT / build / "paper_camera_ready.bbl").read_text(encoding="utf-8")
    normalized = OUT / "paper_camera_ready.bbl"
    normalized.write_text("\n".join(line.rstrip() for line in bibliography.splitlines()) + "\n",
                          encoding="utf-8", newline="\n")
    pairs.append((normalized, DEST / "event_stock_reaction_ieee.bbl"))
    pairs += [(path, DEST / "figures" / path.name) for path in (OUT / "figures").iterdir() if path.is_file()]
    rows = []
    for source, destination in pairs:
        before = digest(destination) if destination.exists() else None
        destination.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(source, destination)
        assert digest(source) == digest(destination)
        rows.append({"source": source.relative_to(ROOT).as_posix(),
                     "destination": destination.relative_to(ROOT).as_posix(),
                     "previous_sha256": before, "final_sha256": digest(destination)})
    record = {"authorization": "User follow-up: all final edits must be in paper_ieee/event_stock_reaction_ieee",
              "originals_preserved": len(originals), "files": rows}
    (OUT / "audit/paper_ieee_sync_manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Preserved {len(originals)} original files; synchronized {len(rows)} IEEE files.")


if __name__ == "__main__":
    main()

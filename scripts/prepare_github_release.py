"""Export the complete research handoff without modifying the working project."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "github_release/Stock-Hybrid-Event-Extraction-and-Selective-Reaction-Prediction"
ROOTS = ["src", "scripts", "configs", "tests", "data", "models", "reports", "docs", "paper_ieee",
         "camera_ready", "thesis_report", "archive", "notebooks", "outputs", "logs", "DATN_VoThanhVinh_20226074"]
TEMP_PARTS = {".git", "venv", ".venv", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", "build", "source_bundle"}
TEMP_SUFFIXES = {".pyc", ".pyo", ".aux", ".blg", ".fdb_latexmk", ".fls", ".log", ".out", ".toc",
                 ".lof", ".lot", ".nav", ".snm", ".vrb", ".tmp", ".bak"}
SECRET_PATTERNS = [re.compile(rb"gh[pousr]_[A-Za-z0-9]{30,}"), re.compile(rb"github_pat_[A-Za-z0-9_]{40,}"),
                   re.compile(rb"AKIA[A-Z0-9]{16}"), re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")]


def digest(path: Path) -> str:
    """Return a digest while keeping the source file unchanged."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def exclusion(path: Path) -> str:
    """Exclude credentials, environments and reproducible compilation products."""
    if path.is_symlink():
        return "symlink not followed"
    if path.name == ".env" or (path.name.startswith(".env.") and path.name != ".env.example"):
        return "local environment/credentials"
    if set(path.parts).intersection(TEMP_PARTS) or any(p.startswith("build-") or p.startswith("clean-") for p in path.parts):
        return "local environment or reproducible build directory"
    if path.suffix.lower() in TEMP_SUFFIXES or path.name.endswith(".synctex.gz"):
        return "bytecode, temporary output or compilation intermediate"
    if path.suffix.lower() in {".pem", ".key"}:
        return "private-key-like filename"
    return ""


def main() -> None:
    """Copy artifacts to a clean repository tree and record every decision."""
    assert DEST.resolve().is_relative_to(ROOT.resolve())
    assert (DEST / "README.md").exists(), "Prepare the handoff README first"
    assert not (DEST / ".git").exists(), "Refusing to overwrite an initialized export"
    copied, excluded = [], []
    sources = [ROOT / name for name in ["LICENSE", "requirements.txt", "run_pipeline.py", "method_event_based_stock_prediction.txt"]]
    for folder in ROOTS:
        sources.extend(p for p in (ROOT / folder).rglob("*") if p.is_file())
    for path in sorted(sources):
        rel = path.relative_to(ROOT)
        reason = exclusion(rel)
        if reason:
            excluded.append({"source_path": rel.as_posix(), "bytes": path.stat().st_size, "reason": reason})
            continue
        target_rel = Path("submission") / rel if rel.parts[0] == "DATN_VoThanhVinh_20226074" else rel
        target = DEST / target_rel
        if path.stat().st_size >= 95 * 1024 * 1024:
            raise RuntimeError(f"Large-file storage decision required: {rel}")
        if path.suffix.lower() in {".py", ".md", ".txt", ".json", ".jsonl", ".csv", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".tex", ".bib"}:
            content = path.read_bytes()
            if any(pattern.search(content) for pattern in SECRET_PATTERNS):
                raise RuntimeError(f"Credential-like content must be reviewed before publication: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashed = digest(path)
        assert digest(target) == hashed
        copied.append({"source_path": rel.as_posix(), "repository_path": target_rel.as_posix(),
                       "bytes": path.stat().st_size, "sha256": hashed})
    legacy = DEST / "docs/legacy_pipeline_readme.md"
    shutil.copy2(ROOT / "README.md", legacy)
    copied.append({"source_path": "README.md", "repository_path": "docs/legacy_pipeline_readme.md",
                   "bytes": legacy.stat().st_size, "sha256": digest(legacy)})
    # Keep environment/runtime omissions explicit without enumerating installed libraries.
    for name in [".env", ".git", ".agents", ".github", "Microsoft", "venv", "__pycache__", "tmp", "texput.log"]:
        if (ROOT / name).exists():
            excluded.append({"source_path": name, "bytes": "", "reason": "local credentials, runtime/integration state or generated output"})
    release = DEST / "release"
    release.mkdir(exist_ok=True)
    for filename, rows, fields in [
        ("file_manifest.csv", copied, ["source_path", "repository_path", "bytes", "sha256"]),
        ("excluded_files.csv", excluded, ["source_path", "bytes", "reason"])]:
        with (release / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    parsed = 0
    for directory in ["src", "scripts", "tests"]:
        for path in (DEST / directory).rglob("*.py"):
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            parsed += 1
    info = {"repository_name": DEST.name, "title": "Stock Hybrid Event Extraction & Selective Reaction Prediction",
            "visibility": "private", "source_files_copied": len(copied), "bytes_copied": sum(r["bytes"] for r in copied),
            "exclusion_records": len(excluded), "python_sources_parsed": parsed,
            "original_files_deleted": 0, "collection_extraction_training_performed": False,
            "source_pdf_sha256": digest(ROOT / "paper_ieee/event_stock_reaction_ieee.pdf")}
    (release / "export_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

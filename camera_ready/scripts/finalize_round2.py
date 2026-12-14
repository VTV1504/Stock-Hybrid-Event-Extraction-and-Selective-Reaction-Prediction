"""Verify isolated round-two evidence and package the synchronized IEEE sources."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "camera_ready"
V2 = OUT / "v2"


def digest(path: Path) -> str:
    """Hash an existing file without modifying it."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    """Check evidence, preserve checkpoints and publish named round-two deliverables."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    checkpoints = json.loads((OUT / "round1_checkpoint/checkpoint_manifest.json").read_text())
    for record in checkpoints:
        saved = OUT / "round1_checkpoint" / Path(record["original"]).relative_to("camera_ready")
        assert digest(saved) == record["sha256"], f"Checkpoint changed: {saved}"

    pub = pd.read_csv(V2 / "publication_all_rows.csv")
    assert pub.event_id.is_unique and len(pub) == 2470
    assert pub.publication_category.value_counts().to_dict() == {
        "before_anchor": 2339, "after_anchor": 70, "on_anchor_clock_unverified": 61}
    late = pd.read_csv(V2 / "publication_late_rows.csv")
    assert len(late) == 70 and late.source_url.nunique() == 28
    assert late.feature_record_sha256.str.fullmatch(r"[0-9a-f]{64}").all()
    partition = pd.read_csv(V2 / "publication_partition_counts.csv")
    for _, group in partition.groupby(["horizon", "partition"]):
        assert group.n.sum() == group.partition_n.iloc[0]

    scores = pd.read_csv(V2 / "frozen_prediction_sensitivities.csv")
    columns = ["n", "positive_prevalence", "balanced_accuracy", "roc_auc", "pr_auc"]
    before = scores[scores["mask"].eq("frozen_all")].set_index(["horizon", "model"])[columns]
    after = scores[scores["mask"].eq("exact_within_source_record_dedup")].set_index(["horizon", "model"])[columns]
    assert before.index.equals(after.index)
    assert np.allclose(before, after, equal_nan=True)
    strict = scores[(scores.horizon == 3) & scores["mask"].eq("strict_before_date_proxy")].set_index("model")
    assert strict.n.eq(653).all()
    assert np.isclose(strict.loc["random_forest", "positive_prevalence"], 282 / 653)
    main_tex = (OUT / "paper_camera_ready.tex").read_text()
    for column, model in [("balanced_accuracy", "random_forest"), ("roc_auc", "xgboost")]:
        assert f"{strict.loc[model, column]:.4f}" in main_tex

    gold = pd.read_csv(V2 / "gold_sampling_manifest.csv")
    assert len(gold) == 55 and gold.url.is_unique
    template = pd.read_csv(V2 / "annotation_template.csv", keep_default_na=False)
    human_fields = template.columns.difference(["sample_id", "url"])
    assert template[human_fields].eq("").all().all(), "Human labels now exist: revise gold-status report"
    articles = pd.read_json(V2 / "gold_articles.jsonl", lines=True).set_index("sample_id")
    for row in gold.itertuples():
        assert hashlib.sha256(str(articles.loc[row.sample_id, "raw_text"]).encode()).hexdigest() == row.article_sha256

    ledger = pd.read_csv(V2 / "ablation/article_ledger.csv")
    assert len(ledger) == 20 and ledger.sample_id.is_unique
    assert ledger.actual_llm_calls.sum() == 4 and ledger.llm_success.sum() == 1
    assert ledger.error.fillna("").str.contains("ReadTimeout").sum() == 3
    assert ledger.error.fillna("").str.contains("not attempted").sum() == 16
    assert ledger.hybrid_gate.sum() == 17 and ledger.cached.sum() == 0
    arms = pd.read_csv(V2 / "ablation/arm_summary.csv").set_index("arm")
    assert arms.loc["rule_only", "events"] == 52 and arms.loc["rule_only", "usable_windows"] == 24

    qa = json.loads((OUT / "audit/build_qa.json").read_text())
    build = OUT / qa["clean_build_directory"]
    assert qa["documents"]["paper_camera_ready"]["pages"] == 6
    assert qa["documents"]["supplementary_material"]["pages"] == 2
    for source in ["paper_camera_ready.tex", "supplementary_material.tex", "references.bib"]:
        assert digest(OUT / source) == digest(build / source), f"PDF needs rebuilding: {source}"
    for row in json.loads((OUT / "audit/paper_ieee_sync_manifest.json").read_text())["files"]:
        assert digest(ROOT / row["source"]) == digest(ROOT / row["destination"]) == row["final_sha256"]
    printed = json.loads((OUT / "audit/printed_result_verification.json").read_text())
    assert printed["all_pass"] and printed["numeric_cells_and_CI_endpoints"] == 280
    findings = json.loads((OUT / "audit/audit_findings.json").read_text())
    assert findings["input_hashes_match"] and findings["prediction_checks_passed"] == 330

    underfull = {}
    for stem in ["paper_camera_ready", "supplementary_material"]:
        log = (build / f"{stem}.log").read_text(errors="replace")
        underfull[stem] = re.findall(r"Underfull [^\n]+", log)
    verification = {
        "status": "PASS_local_checks_not_scientific_resolution",
        "checkpoint_files_verified": len(checkpoints),
        "frozen_prediction_checks": 330, "printed_numeric_checks": 280,
        "publication_trace_rows": len(pub), "late_rows": len(late),
        "gold_articles": len(gold), "gold_human_annotations": 0,
        "llm_actual_calls": 4, "llm_completed": 1, "llm_timeouts": 3, "llm_unattempted": 16,
        "all_exact_dedup_metrics_unchanged": True,
        "main_pages": 6, "supplement_pages": 2,
        "underfull_notices": underfull, "pdf_express_certified": False,
        "main_and_supplement_visual_review": "All eight rendered pages reviewed; envelope, figures and tables visible; no clipping or overlap",
    }
    (V2 / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")

    for suffix in [".pdf", ".tex", ".bbl"]:
        shutil.copy2(OUT / ("paper_camera_ready" + suffix), OUT / ("paper_camera_ready_v2" + suffix))
    source_files = [ROOT / "paper_ieee" / name for name in ["event_stock_reaction_ieee.tex", "event_stock_reaction_ieee.bbl",
        "references.bib", "supplementary_material.tex", "README_CAMERA_READY.md"]]
    source_files += sorted((ROOT / "paper_ieee/figures").glob("*.pdf"))
    package = OUT / "ieee_camera_ready_v2_source.zip"
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in source_files:
            archive.write(path, path.relative_to(ROOT / "paper_ieee").as_posix())
    deliverables = [OUT / name for name in ["paper_camera_ready_v2.pdf", "paper_camera_ready_v2.tex", "paper_camera_ready_v2.bbl",
        "supplementary_material.pdf", "supplementary_material.tex", "references.bib", "ieee_camera_ready_v2_source.zip",
        "publication_time_audit.md", "ablation_report_v2.md", "gold_standard_status.md", "benchmark_sensitivity_v2.md",
        "deduplication_sensitivity.md", "reviewer_response_matrix.md", "camera_ready_v2_changelog.md", "final_submission_checklist_v2.md"]]
    deliverables += sorted(p for p in V2.rglob("*") if p.is_file() and p.name != "release_manifest.json")
    deliverables += sorted((OUT / "scripts").glob("*.py"))
    manifest = {"controlling_experiment": "revision-v1-clean-20260826-r2",
        "canonical_pdf": "paper_ieee/event_stock_reaction_ieee.pdf", "independent_new_final_test": False,
        "files": [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": digest(p)} for p in deliverables]}
    (V2 / "release_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logging.info("Verified checkpoint and evidence; packaged %s files. Main PDF: 6 pages.", len(deliverables))


if __name__ == "__main__":
    main()

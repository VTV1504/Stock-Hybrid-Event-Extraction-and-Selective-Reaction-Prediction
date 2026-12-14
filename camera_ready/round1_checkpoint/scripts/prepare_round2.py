"""Freeze the first camera-ready checkpoint and outcome-blind round-two plans."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "camera_ready"


def main() -> None:
    """Checkpoint before edits, then deterministically sample article cohorts."""
    checkpoint = OUT / "round1_checkpoint"
    if not checkpoint.exists():
        sources = [p for p in OUT.rglob("*") if p.is_file() and not set(p.relative_to(OUT).parts).intersection(
            {"accepted_snapshot", "build", "source_bundle", "__pycache__", "round1_checkpoint", "v2"})]
        checkpoint.mkdir()
        ledger = []
        for path in sources:
            dest = checkpoint / path.relative_to(OUT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
            ledger.append({"original": path.relative_to(ROOT).as_posix(),
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        for path in (ROOT / "paper_ieee").glob("*.tex"):
            dest = checkpoint / "canonical_ieee" / path.name
            dest.parent.mkdir(exist_ok=True)
            shutil.copy2(path, dest)
        (checkpoint / "checkpoint_manifest.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    target = OUT / "v2"
    target.mkdir(exist_ok=True)
    if (target / "analysis_plan.json").exists():
        print("Existing plan retained; no resampling.")
        return
    articles = pd.read_json(ROOT / "data/raw/cafef_articles.jsonl", lines=True).sort_values("url")
    events = pd.read_csv(ROOT / "data/processed/extracted_events_validated_recovered.csv", low_memory=False)
    stats = events.groupby("source_url").agg(count=("event_id", "size"),
        invalid=("validation_status", lambda x: x.eq("invalid").any()),
        warning=("validation_status", lambda x: x.eq("warning").any()),
        valid=("validation_status", lambda x: x.eq("valid").any()))
    cohort = articles.merge(stats, left_on="url", right_index=True, how="left")
    def stratum(row: pd.Series) -> str:
        if row.get("invalid") is True or row.get("invalid") == True:
            return "invalid"
        if pd.isna(row.get("count")):
            return "no_extracted_event"
        if row["count"] > 1:
            return "multi_event"
        return "single_warning" if row["warning"] else "single_valid"
    cohort["stratum"] = cohort.apply(stratum, axis=1)
    gold = pd.concat([g.sample(min(12, len(g)), random_state=42) for _, g in cohort.groupby("stratum")])
    pilot = pd.concat([g.sample(min(4, len(g)), random_state=42) for _, g in cohort.groupby("stratum")])
    for name, frame in [("gold", gold), ("ablation", pilot)]:
        frame = frame.sort_values("url").reset_index(drop=True)
        frame["sample_id"] = [f"V2-{name}-{i:03}" for i in range(len(frame))]
        frame["article_sha256"] = frame.raw_text.apply(lambda x: hashlib.sha256(str(x).encode()).hexdigest())
        frame[["sample_id", "url", "stratum", "article_sha256", "valid", "warning", "invalid"]].to_csv(
            target / f"{name}_sampling_manifest.csv", index=False)
        frame[["sample_id", "url", "title", "published_date", "raw_text"]].to_json(
            target / f"{name}_articles.jsonl", orient="records", lines=True, force_ascii=False)
        if name == "gold":
            template = frame[["sample_id", "url"]].copy()
            for field in ["annotator_id", "annotation_date", "article_has_event", "event_identity", "gold_event_local_id",
                          "ticker", "event_type", "ex_right_date", "record_date", "payment_date", "cash_dividend_rate",
                          "cash_dividend_per_share", "stock_dividend_rate", "rights_ratio", "issue_price", "evidence_quote",
                          "field_ambiguity", "adjudicator_id", "adjudication_decision", "notes"]:
                template[field] = ""
            template.to_csv(target / "annotation_template.csv", index=False)
    plan = {"status": "retrospective_not_independent_confirmation", "seed": 42,
            "controlling_experiment": "revision-v1-clean-20260826-r2",
            "publication_masks": ["frozen_all", "on_or_before_date_proxy", "strict_before_date_proxy"],
            "publication_note": "No refit; evaluate saved predictions. Date compatibility is not verified first-publication eligibility.",
            "deduplication": "Within source URL only; exact normalized description plus ticker, dates, type and financial terms. No outcome keys.",
            "dedup_keys": ["source_url", "ticker", "adjusted_event_date", "event_type", "ex_right_date", "record_date",
                           "payment_date", "cash_dividend_rate", "cash_dividend_per_share", "stock_dividend_rate",
                           "rights_ratio", "issue_price", "event_description"],
            "ablation": {"articles": len(pilot), "max_chars": 2800, "temperature": 0, "top_p": 0.2,
                         "num_predict": 1536, "seed": 42, "timeout_seconds": 90, "stop_after_consecutive_failures": 3,
                         "arms": ["rule_only", "llm_only", "hybrid"],
                         "same_excerpt_and_schema": True, "separate_date_recovery": False,
                         "llm_failure": "No rule substitution in LLM-only. Hybrid retains rules on a failed call.",
                         "cache": "Reuse pilot LLM response for hybrid; report actual calls separately from route-equivalent calls."}}
    (target / "analysis_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(json.dumps({"gold": len(gold), "pilot": len(pilot), "strata": cohort.stratum.value_counts().to_dict()}, indent=2))


if __name__ == "__main__":
    main()

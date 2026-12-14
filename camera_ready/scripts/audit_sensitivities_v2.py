"""Audit publication/identity and rescore frozen predictions, without refitting."""
from __future__ import annotations

import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from src.evaluation.config import load_revision_config
from src.evaluation.splitting import chronological_revision_split
from src.evaluation.metrics import safe_binary_metrics

OUT = ROOT / "camera_ready/v2"
EXP = ROOT / "reports/experiments/revision-v1-clean-20260826-r2"


def normalized(value: object) -> str:
    """Canonicalize whitespace/case only, without merging semantic meanings."""
    if pd.isna(value):
        return "<MISSING>"
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def markdown(frame: pd.DataFrame) -> str:
    """Render a bounded numeric results table."""
    f = frame.copy()
    for c in f.select_dtypes(include="float"):
        f[c] = f[c].map(lambda v: f"{v:.4f}" if pd.notna(v) else "unavailable")
    return "\n".join(["| " + " | ".join(f.columns) + " |", "| " + " | ".join(["---"]*len(f.columns)) + " |"] +
        ["| " + " | ".join(map(str, row)) + " |" for row in f.itertuples(index=False, name=None)])


def main() -> None:
    """Execute the prespecified retrospective masks and leave original outputs intact."""
    plan = json.loads((OUT / "analysis_plan.json").read_text())
    manifest = json.loads((EXP / "manifest.json").read_text())
    full = pd.read_csv(ROOT / manifest["input_dataset"], low_memory=False)
    assert full.event_id.is_unique
    assert hashlib.sha256((ROOT / manifest["input_dataset"]).read_bytes()).hexdigest() == manifest["input_dataset_sha256"]
    articles = pd.DataFrame([json.loads(line) for line in (ROOT / "data/raw/cafef_articles.jsonl").read_text(encoding="utf-8").splitlines()])
    article_cols = ["url", "published_at", "published_date", "crawled_at", "raw_text"]
    joined = full.merge(articles[article_cols], left_on="source_url", right_on="url", how="left", validate="many_to_one")
    pub = pd.to_datetime(joined.source_published_date, errors="coerce").dt.normalize()
    anchor = pd.to_datetime(joined.adjusted_event_date, errors="coerce").dt.normalize()
    cached_date = pd.to_datetime(joined.published_date, errors="coerce").dt.normalize()
    # Published-at is the first date-like match on whole-page text, not a
    # saved schema.org datePublished/dateModified record. Its clock is unverified.
    raw_date = pd.to_datetime(joined.published_at, errors="coerce", format="mixed", dayfirst=True).dt.normalize()
    unreliable = pub.isna() | anchor.isna() | cached_date.isna() | raw_date.isna() | pub.ne(cached_date) | pub.ne(raw_date)
    joined["publication_category"] = np.select([unreliable, pub.lt(anchor), pub.eq(anchor), pub.gt(anchor)],
        ["missing_or_inconsistent", "before_anchor", "on_anchor_clock_unverified", "after_anchor"], default="missing_or_inconsistent")
    joined["timestamp_semantics"] = "first_page_regex_match; first_publication_vs_update_unverified"
    joined["lag_days"] = (pub-anchor).dt.days
    features = manifest["feature_columns"]
    joined["feature_record_sha256"] = joined[features].apply(
        lambda r: hashlib.sha256(r.to_json().encode()).hexdigest(), axis=1)
    evidence_columns = ["event_id", "ticker", "event_type", "ex_right_date", "adjusted_event_date", "source_url",
        "source_title", "source_published_date", "published_at", "published_date", "crawled_at", "publication_category",
        "timestamp_semantics", "lag_days", "feature_record_sha256", "event_description", "raw_evidence"]
    joined[evidence_columns].to_csv(OUT / "publication_all_rows.csv", index=False)
    late = joined[joined.publication_category.eq("after_anchor")]
    late[evidence_columns].to_csv(OUT / "publication_late_rows.csv", index=False)
    joined.loc[late.index, ["event_id", *features]].to_csv(OUT / "late_row_feature_records.csv", index=False)
    candidate_rows = []
    for _, row in late.iterrows():
        candidates = joined[(joined.ticker == row.ticker) & (joined.event_type == row.event_type)
            & (joined.adjusted_event_date == row.adjusted_event_date) & joined.source_url.ne(row.source_url)
            & joined.publication_category.eq("before_anchor")]
        for _, candidate in candidates.iterrows():
            candidate_rows.append({"late_event_id": row.event_id, "candidate_event_id": candidate.event_id,
                "late_url": row.source_url, "candidate_url": candidate.source_url,
                "candidate_date": candidate.source_published_date, "ticker": row.ticker,
                "adjusted_event_date": row.adjusted_event_date, "late_description": row.event_description,
                "candidate_description": candidate.event_description, "decision": "unverified_candidate_not_rescued"})
    pd.DataFrame(candidate_rows, columns=["late_event_id", "candidate_event_id", "late_url", "candidate_url", "candidate_date",
        "ticker", "adjusted_event_date", "late_description", "candidate_description", "decision"]).to_csv(OUT / "earlier_source_candidates.csv", index=False)

    keys = plan["dedup_keys"]
    key_frame = full[keys].map(normalized)
    exact_duplicate = key_frame.duplicated(keep="first") & full.event_description.fillna("").str.strip().ne("")
    joined["keep_exact_record"] = ~exact_duplicate.to_numpy()
    grouped = full.duplicated(["ticker", "adjusted_event_date", "event_type"], keep=False)
    manual = full.loc[grouped, ["event_id", *keys]].copy()
    for field in ["reviewer_id", "decision_same_action_distinct_component_uncertain", "canonical_event_id", "source_evidence", "adjudication"]:
        manual[field] = ""
    manual.to_csv(OUT / "semantic_identity_review_template.csv", index=False)
    exact_members = key_frame.duplicated(keep=False)
    full.loc[exact_members, ["event_id", *keys]].assign(removed=exact_duplicate[exact_members]).to_csv(OUT / "exact_record_duplicate_members.csv", index=False)
    joined = joined.set_index("event_id")
    prices = pd.read_csv(ROOT / manifest["price_dataset"])
    config = load_revision_config(ROOT / "configs/revision_evaluation.json")
    splits, scores = [], []
    metrics = pd.read_csv(EXP / "revision_model_metrics.csv")
    for h in [1, 3, 5, 10]:
        values = full[f"abnormal_return_{h}d"]
        binary = full[values.abs().gt(config.neutral_zone)].copy()
        split = chronological_revision_split(binary, prices, config)
        for part_name in ["train", "calibration_fit", "calibration_policy", "final_test"]:
            part = getattr(split, part_name)
            info = joined.loc[part.event_id]
            for category in ["before_anchor", "on_anchor_clock_unverified", "after_anchor", "missing_or_inconsistent"]:
                splits.append({"horizon": h, "partition": part_name, "category": category,
                    "n": int(info.publication_category.eq(category).sum()), "partition_n": len(part),
                    "exact_record_duplicates": int((~info.keep_exact_record).sum())})
        models = ["majority_class"] if h == 1 else ["majority_class", "event_prior", "logistic_regression", "random_forest", "xgboost"]
        for model in models:
            if model == "majority_class":
                pred = split.final_test.copy()
                pred[f"revision_target_{h}d"] = (pred[f"abnormal_return_{h}d"] > config.neutral_zone).astype(int)
                pred["calibrated_probability"] = 0.0
                threshold = 0.5
            else:
                pred = pd.read_csv(EXP / f"{model}_tplus{h}_final_predictions.csv")
                threshold = float(metrics[(metrics.model == model) & (metrics.horizon == h)].classification_threshold.iloc[0])
                assert set(pred.event_id) == set(split.final_test.event_id)
            info = joined.loc[pred.event_id].reset_index()
            masks = {"frozen_all": np.ones(len(pred), dtype=bool),
                "on_or_before_date_proxy": info.publication_category.isin(["before_anchor", "on_anchor_clock_unverified"]).to_numpy(),
                "strict_before_date_proxy": info.publication_category.eq("before_anchor").to_numpy(),
                "exact_within_source_record_dedup": info.keep_exact_record.to_numpy()}
            for mask_name, mask in masks.items():
                result = safe_binary_metrics(pred.loc[mask, f"revision_target_{h}d"].to_numpy(),
                    pred.loc[mask, "calibrated_probability"].to_numpy(), threshold)
                scores.append({"horizon": h, "model": model, "mask": mask_name, "classification_threshold": threshold,
                    "removed": int((~mask).sum()), "analysis": "retrospective_saved_prediction_rescoring_no_refit", **result})
    scores = pd.DataFrame(scores)
    scores.to_csv(OUT / "frozen_prediction_sensitivities.csv", index=False)
    pd.DataFrame(splits).to_csv(OUT / "publication_partition_counts.csv", index=False)
    publication_scores = scores[scores["mask"].ne("exact_within_source_record_dedup")]
    publication_scores.to_csv(OUT / "publication_time_sensitivity.csv", index=False)
    scores[scores["mask"].isin(["frozen_all", "exact_within_source_record_dedup"])].to_csv(OUT / "deduplication_sensitivity.csv", index=False)
    summary = {"rows": len(full), "publication_counts": joined.publication_category.value_counts().to_dict(),
        "late_distinct_urls": late.source_url.nunique(), "earlier_source_candidate_pairs": len(candidate_rows),
        "late_rows_with_candidate": len({r['late_event_id'] for r in candidate_rows}),
        "rescued_rows": 0, "strict_duplicate_members": int(exact_members.sum()),
        "exact_duplicates_removed": int(exact_duplicate.sum()), "rows_after_exact_dedup": int((~exact_duplicate).sum()),
        "manual_review_rows": int(grouped.sum())}
    (OUT / "sensitivity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table = publication_scores[(publication_scores.horizon == 3) & publication_scores.model.isin(["random_forest", "xgboost"])][
        ["model", "mask", "n", "positive_prevalence", "balanced_accuracy", "roc_auc", "pr_auc"]]
    report = """# Publication-time audit and retrospective sensitivity

Status: PARTIAL. Frozen confirmatory results are unchanged. No classifier, calibrator or threshold was refitted. The masks were recorded in `v2/analysis_plan.json` before these sensitivity metrics were computed. This is not a new prospective validation and cannot remove training/calibration contamination.

## Timestamp provenance

`CafeFArticleCrawler._extract_published_at` takes the first matching date/time string from whole-page text. `run_pipeline.add_article_raw_text` normalizes this into `published_date`; events inherit it as `source_published_date`. `crawled_at` is separately generated in UTC. The archive does not preserve schema.org `datePublished`/`dateModified`, the selected DOM element, or versioned HTML. Consequently, the stored time cannot establish first publication versus update, and the captured clock cannot be treated as verified publication-time availability. This is not simply an assumption that the crawl date is the publication date. We do not re-fetch current pages as proof of historical availability.

`publication_all_rows.csv` traces every row; `publication_late_rows.csv` and `late_row_feature_records.csv` contain the late cases, source URLs, raw timestamp strings, descriptions and the 63-column feature-record hashes. Missing, inconsistent or nonparseable timestamps are classified separately from before/same-day/after-anchor comparisons. Same-day clocks are deliberately untrusted.

## Counts

""" + "```json\n" + json.dumps(summary, indent=2) + "\n```\n\n" + markdown(
        pd.DataFrame(splits).pivot(index=["horizon", "partition"], columns="category", values="n").reset_index()
    ) + "\n\nSee `v2/publication_partition_counts.csv` for machine-readable counts.\n\n## Rescoring frozen predictions\n\n" + markdown(table) + """

`on_or_before_date_proxy` excludes recorded post-anchor and inconsistent/missing dates; `strict_before_date_proxy` additionally excludes all same-day cases. Both are date-proxy restrictions, NOT verified first-publication eligibility. All available models at T+3/T+5/T+10 and the corrected T+1 training-majority rule are in `v2/publication_time_sensitivity.csv`. T+1 learned models remain protocol-blocked.

Models and thresholds remain those fitted/calibrated on the original partitions, including their potentially ineligible rows. Thus a small metric change after test-only filtering does not prove leakage is harmless or produce a deployable model. A proper future refit must lock eligibility before fitting/calibration and evaluate a new period. The old final test cannot choose between the two masks.

The strict T+3 restriction removes 11 late and 12 same-day cases, all negative. The 282 positives remain, raising prevalence from 0.4172 to 0.4319. In particular, the higher restricted PR-AUC is not evidence of a better method: its prevalence baseline and evaluated cohort have changed.

## Earlier-source evidence

`v2/earlier_source_candidates.csv` lists cross-URL candidates within the controlling modeling rows with the same ticker/anchor/type and an earlier recorded date. This is not an exhaustive entity search of all cached text or external sources. These are retrieval leads only: coarse event identity and recorded publication dates do not verify identical terms or first-publication time. No row is rescued, re-timestamped or silently reassigned to another source. Human source/identity adjudication with time-stamped archival evidence remains required.
"""
    (ROOT / "camera_ready/publication_time_audit.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

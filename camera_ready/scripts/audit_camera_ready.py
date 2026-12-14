"""Audit frozen artifacts without fitting models or modifying research inputs."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "camera_ready"
AUDIT = OUT / "audit"
EXPERIMENT = ROOT / "reports/experiments/revision-v1-clean-20260826-r2"
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from src.evaluation.config import load_revision_config
from src.evaluation.metrics import safe_binary_metrics, evaluate_selective_predictions
from src.evaluation.prediction import expected_calibration_error
from src.evaluation.splitting import chronological_revision_split
from src.labels.advanced_labeling import build_market_benchmark

LOGGER = logging.getLogger(__name__)


def digest(path: Path) -> str:
    """Hash an existing source or result artifact."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def markdown(frame: pd.DataFrame) -> str:
    """Render a compact audit table without an optional tabulate dependency."""
    shown = frame.fillna("").astype(str)
    rows = ["| " + " | ".join(shown.columns) + " |",
            "| " + " | ".join(["---"] * len(shown.columns)) + " |"]
    rows += ["| " + " | ".join(v.replace("|", "/").replace("\n", " ") for v in row) + " |"
             for row in shown.itertuples(index=False, name=None)]
    return "\n".join(rows)


def inventory(manifest: dict[str, Any]) -> None:
    """Record original files and refuse silent changes during repeated audits."""
    paths = set((ROOT / "paper_ieee").rglob("*"))
    paths |= set(EXPERIMENT.rglob("*"))
    paths |= set((ROOT / "reports/results/temporal").rglob("*"))
    paths |= set((ROOT / "reports/results/sensitivity").rglob("*"))
    paths |= set((ROOT / "src/evaluation").glob("*.py"))
    paths |= set((ROOT / "src/extraction").glob("*.py"))
    paths |= set((ROOT / "data/cache/llm_extractions").glob("*"))
    for rel in [manifest["input_dataset"], manifest["price_dataset"], manifest["config_path"],
                "data/raw/cafef_articles.jsonl", "data/raw/cafef_article_links.csv",
                "data/processed/extracted_events_validated.csv",
                "data/processed/extracted_events_validated_recovered.csv",
                "data/processed/event_windows.csv", "src/labels/advanced_labeling.py",
                "src/llm_extractor.py", "src/event_validator.py",
                "src/debug_event_window_builder.py",
                "scripts/run_revision_experiments.py",
                "reports/results/baseline/revision-v1-clean-20260826-r2_majority_correction.csv"]:
        paths.add(ROOT / rel)
    rows = []
    for path in sorted(paths):
        if path.is_file() and "__pycache__" not in path.parts:
            rows.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
                         "sha256": digest(path)})
    current = pd.DataFrame(rows)
    frozen = AUDIT / "original_artifact_inventory.csv"
    if frozen.exists():
        old = pd.read_csv(frozen)
        joined = old.merge(current, on="path", suffixes=("_before", "_after"), how="left")
        # The user subsequently requested final files in paper_ieee. Originals
        # must still match the immutable snapshot; scientific inputs stay frozen.
        published = AUDIT / "paper_ieee_sync_manifest.json"
        for row in joined.itertuples(index=False):
            if published.exists() and row.path.startswith("paper_ieee/"):
                snapshot = OUT / "accepted_snapshot" / Path(row.path).relative_to("paper_ieee")
                assert digest(snapshot) == row.sha256_before, f"Snapshot changed: {row.path}"
            else:
                assert row.sha256_before == row.sha256_after, f"An original artifact changed: {row.path}"
        if published.exists():
            for row in json.loads(published.read_text(encoding="utf-8"))["files"]:
                assert digest(ROOT / row["destination"]) == row["final_sha256"]
                assert digest(ROOT / row["source"]) == row["final_sha256"]
    else:
        current.to_csv(frozen, index=False)


def verify_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Recompute reported values from frozen predictions, without refitting."""
    rows = []
    for _, row in metrics.iterrows():
        model, h = row["model"], int(row.horizon)
        predictions = pd.read_csv(EXPERIMENT / f"{model}_tplus{h}_final_predictions.csv")
        y = predictions[f"revision_target_{h}d"].to_numpy()
        p = predictions.calibrated_probability.to_numpy()
        measured = safe_binary_metrics(y, p, float(row.classification_threshold))
        for name, value in measured.items():
            key = f"final_{name}"
            if key in row.index:
                rows.append({"model": model, "horizon": h, "metric": key,
                             "stored": row[key], "recomputed": value,
                             "pass": bool(np.isclose(value, row[key], atol=1e-10))})
        selected = evaluate_selective_predictions(y, p, float(row.classification_threshold),
                                                 float(row.selection_threshold))
        for name, value in selected.items():
            key = f"selective_{name}"
            if key in row.index and isinstance(value, (int, float)):
                rows.append({"model": model, "horizon": h, "metric": key,
                             "stored": row[key], "recomputed": value,
                             "pass": bool(np.isclose(value, row[key], atol=1e-10, equal_nan=True))})
        ece = expected_calibration_error(y, p)
        rows.append({"model": model, "horizon": h, "metric": "calibrated_ece",
                     "stored": row.calibrated_ece, "recomputed": ece,
                     "pass": bool(np.isclose(ece, row.calibrated_ece, atol=1e-10))})
    result = pd.DataFrame(rows)
    result.to_csv(AUDIT / "prediction_metric_verification.csv", index=False)
    assert result["pass"].all(), "Frozen prediction metric verification failed"
    return result


def verify_main_table(metrics: pd.DataFrame, correction: pd.DataFrame) -> None:
    """Check each numeric cell in accepted Table I, including corrected majority."""
    tex = (OUT / "accepted_snapshot/event_stock_reaction_ieee.tex").read_text(encoding="utf-8")
    table = tex.split("\\label{tab:main}")[1].split("\\end{table*}")[0]
    names = {"Majority": "majority_class", "Event prior": "event_prior",
             "Logistic Regression": "logistic_regression", "Random Forest": "random_forest",
             "XGBoost": "xgboost"}
    columns = ["n", "positive_prevalence", "accuracy", "balanced_accuracy", "f1", "roc_auc", "pr_auc"]
    rows = []
    for line in table.splitlines():
        if not re.match(r"^\d+\s*&", line):
            continue
        cells = [re.sub(r"\\textbf\{([^}]+)\}", r"\1", c.strip())
                 for c in line.rstrip("\\ ").split("&")]
        h, model = int(cells[0]), names[cells[1]]
        source = correction[correction.horizon.eq(h)].iloc[0] if model == "majority_class" else metrics[
            metrics.model.eq(model) & metrics.horizon.eq(h)].iloc[0]
        for column, cell in zip(columns, cells[2:]):
            expected = float(source[column if model == "majority_class" else "final_" + column])
            rows.append({"horizon": h, "model": model, "column": column, "printed": cell,
                         "artifact": expected, "pass": abs(float(cell) - expected) <= 0.000050001})
    frame = pd.DataFrame(rows)
    frame.to_csv(AUDIT / "table_I_verification.csv", index=False)
    assert len(frame) == 105 and frame["pass"].all(), "Table I mismatch"


def split_accounting(full: pd.DataFrame, prices: pd.DataFrame, manifest: dict[str, Any]) -> pd.DataFrame:
    """Reconstruct the exact frozen masks and class counts, not new model fits."""
    config = load_revision_config(ROOT / "configs/revision_evaluation.json")
    rows = []
    timing = []
    ordered = prices.sort_values(["ticker", "date"]).copy()
    ordered["ticker_outcome_10"] = ordered.groupby("ticker").date.shift(-10)
    endpoint = ordered.set_index(["ticker", "date"])["ticker_outcome_10"]
    boundaries = {"train": config.train_end, "calibration_fit": config.calibration_fit_end,
                  "calibration_policy": config.calibration_end, "final_test": config.final_test_end}
    for horizon in [1, 3, 5, 10]:
        values = pd.to_numeric(full[f"abnormal_return_{horizon}d"], errors="coerce")
        binary = full[values.abs() > config.neutral_zone].copy()
        binary["audit_target"] = (values.loc[binary.index] > config.neutral_zone).astype(int)
        split = chronological_revision_split(binary, prices, config)
        expected = manifest["split_audits_by_horizon"][f"tplus{horizon}"]["partitions"]
        for name in ["train", "calibration_fit", "calibration_policy", "final_test"]:
            part = getattr(split, name)
            assert len(part) == expected[name]["final"], f"Split mismatch: {horizon}/{name}"
            rows.append({"horizon": horizon, "partition": name, "n": len(part),
                         "negative": int(part.audit_target.eq(0).sum()),
                         "positive": int(part.audit_target.eq(1).sum()),
                         "prevalence": float(part.audit_target.mean()),
                         **{k: split.audit["partitions"][name][k] for k in
                            ["original", "purged", "embargoed", "missing_outcome", "event_min", "event_max"]}})
            dates = pd.to_datetime(part.adjusted_event_date, errors="coerce")
            published = pd.to_datetime(part.source_published_date, errors="coerce")
            keys = pd.MultiIndex.from_arrays([part.ticker, dates.dt.strftime("%Y-%m-%d")])
            actual_endpoint = pd.to_datetime(endpoint.reindex(keys).to_numpy(), errors="coerce")
            timing.append({"horizon": horizon, "partition": name, "n": len(part),
                           "published_after_anchor": int((published > dates).sum()),
                           "published_on_anchor": int((published == dates).sum()),
                           "ticker_max_outcome_after_boundary": int((actual_endpoint > boundaries[name]).sum()),
                           "ticker_max_outcome_unavailable": int(actual_endpoint.isna().sum())})
    result = pd.DataFrame(rows)
    result.to_csv(AUDIT / "split_class_counts.csv", index=False)
    pd.DataFrame(timing).to_csv(AUDIT / "availability_and_session_audit.csv", index=False)
    return result


def benchmark_audit(full: pd.DataFrame, prices: pd.DataFrame) -> dict[str, Any]:
    """Verify the implemented proxy and stored target arithmetic."""
    market, source = build_market_benchmark(prices)
    comparison = full.copy()
    comparison["adjusted_event_date"] = pd.to_datetime(comparison.adjusted_event_date)
    comparison = comparison.merge(market, how="left", left_on="adjusted_event_date", right_on="date",
                                  suffixes=("", "_recomputed"), validate="many_to_one")
    rows = []
    for h in [1, 3, 5, 10]:
        for kind, expected in [
            ("market_return", comparison[f"market_return_{h}d_recomputed"]),
            ("stock_return", comparison[f"close_a_plus_{h}"] / comparison.close_a - 1),
            ("abnormal_return", comparison[f"stock_return_{h}d"] - comparison[f"market_return_{h}d"]),
        ]:
            actual = comparison[f"{kind}_{h}d"]
            matches = np.isclose(actual, expected, atol=1e-10, equal_nan=True)
            rows.append({"horizon": h, "quantity": kind, "rows": len(actual),
                         "mismatches": int((~matches).sum()),
                         "max_absolute_difference": float((actual - expected).abs().max())})
    verification = pd.DataFrame(rows)
    verification.to_csv(AUDIT / "benchmark_target_verification.csv", index=False)
    assert verification.mismatches.eq(0).all(), "Stored target does not match its source arithmetic"
    daily = prices.sort_values(["ticker", "date"]).copy()
    daily["daily_return"] = daily.groupby("ticker").close.pct_change(fill_method=None)
    daily["gap_days"] = pd.to_datetime(daily.date).groupby(daily.ticker).diff().dt.days
    contributors = daily.groupby("date").daily_return.count()
    summary = {"benchmark_source": source, "rows": len(prices), "tickers": prices.ticker.nunique(),
               "source_counts": prices.price_source.value_counts().to_dict(),
               "mock_rows": int(prices.is_mock_price.astype(str).str.lower().isin(["true", "1"]).sum()),
               "duplicate_ticker_date_members": int(prices.duplicated(["ticker", "date"], keep=False).sum()),
               "missing_close": int(prices.close.isna().sum()),
               "contributors_min": int(contributors.min()), "contributors_median": float(contributors.median()),
               "contributors_max": int(contributors.max()), "zero_contributor_dates": int(contributors.eq(0).sum()),
               "gaps_over_7_calendar_days": int(daily.gap_days.gt(7).sum()),
               "date_min": str(prices.date.min()), "date_max": str(prices.date.max()),
               "official_index_rows": int(prices.ticker.astype(str).str.upper().isin(["VNINDEX", "VN-INDEX", "^VNINDEX"]).sum()),
               "adjustment_fields": [c for c in prices.columns if any(s in c.lower() for s in ["adjust", "factor", "raw_close"])]}
    pd.DataFrame({"date": contributors.index, "contributors": contributors.values}).to_csv(
        AUDIT / "benchmark_daily_coverage.csv", index=False)
    return summary


def duplicates(events: pd.DataFrame, full: pd.DataFrame, articles: pd.DataFrame) -> pd.DataFrame:
    """Count duplicate candidates without removing or relabeling any row."""
    rows = []
    definitions = [
        ("articles", articles, ["url"], "exact URL"),
        ("articles", articles, ["raw_text"], "literal article text"),
        ("recovered_events", events, [c for c in events.columns if c != "event_id"], "identical exported event except id"),
        ("recovered_events", events.dropna(subset=["ticker", "ex_right_date"]),
         ["ticker", "ex_right_date", "event_type"], "coarse identity; parseable dates only"),
        ("modeling_rows", full, ["ticker", "adjusted_event_date", "event_type"], "coarse identity"),
    ]
    for stage, frame, keys, definition in definitions:
        valid = frame.dropna(subset=keys) if stage == "articles" else frame
        mask = valid.duplicated(keys, keep=False)
        rows.append({"stage": stage, "definition": definition, "eligible_rows": len(valid),
                     "members": int(mask.sum()), "excess_rows_keep_first": int(valid.duplicated(keys).sum()),
                     "groups": int(valid.loc[mask].groupby(keys, dropna=False).ngroups)})
    keys = ["ticker", "adjusted_event_date", "event_type"]
    groups = full.groupby(keys, dropna=False).agg(rows=("event_id", "size"), source_urls=("source_url", "nunique"))
    groups = groups[groups.rows > 1].reset_index()
    groups.to_csv(AUDIT / "candidate_duplicate_groups.csv", index=False)
    details = full.merge(groups[keys], on=keys)[["event_id", *keys, "source_url", "cash_dividend_rate",
                                               "stock_dividend_rate", "rights_ratio", "record_date", "payment_date"]]
    details.to_csv(AUDIT / "candidate_duplicate_members.csv", index=False)
    result = pd.DataFrame(rows)
    result.to_csv(AUDIT / "duplicate_counts.csv", index=False)
    return result


def annotation_sample(articles: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Sample blinded article packets; never populate human gold labels."""
    stats = events.groupby("source_url").agg(event_count=("event_id", "size"),
        has_valid=("validation_status", lambda x: x.eq("valid").any()),
        has_warning=("validation_status", lambda x: x.eq("warning").any()))
    cohort = articles.drop_duplicates("url").merge(stats, left_on="url", right_index=True, how="left")
    cohort["event_count"] = cohort.event_count.fillna(0).astype(int)
    cohort["sampling_stratum"] = np.select(
        [cohort.event_count.eq(0), cohort.event_count.gt(1), cohort.has_warning.eq(True)],
        ["no_extracted_event", "multiple_extracted_events", "single_warning"], default="single_other")
    selected = pd.concat([group.sample(n=min(12, len(group)), random_state=42)
                          for _, group in cohort.groupby("sampling_stratum")]).sort_values("url")
    selected = selected.reset_index(drop=True)
    selected["sample_id"] = [f"CR-{i+1:03d}" for i in range(len(selected))]
    curator = selected[["sample_id", "url", "sampling_stratum", "event_count", "has_valid", "has_warning"]]
    curator.to_csv(AUDIT / "annotation_sampling_manifest_curator_only.csv", index=False)
    selected[["sample_id", "url", "title", "published_date", "raw_text"]].to_csv(
        OUT / "annotation_articles.csv", index=False)
    fields = ["annotator_id", "article_has_event", "gold_event_local_id", "event_identity", "ticker", "event_type",
              "ex_right_date", "record_date", "payment_date", "cash_dividend_rate", "cash_dividend_per_share",
              "stock_dividend_rate", "rights_ratio", "issue_price", "evidence_quote", "field_ambiguity", "notes"]
    template = selected[["sample_id", "url"]].copy()
    for column in fields:
        template[column] = ""
    destination = OUT / "annotation_template.csv"
    if destination.exists():
        old = pd.read_csv(destination).fillna("")
        if old[fields].astype(str).ne("").any().any():
            raise RuntimeError("Refusing to overwrite populated human annotations")
    template.to_csv(destination, index=False)
    return curator


def main() -> None:
    """Verify all available evidence and create isolated audit artifacts."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    AUDIT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((EXPERIMENT / "manifest.json").read_text())
    for key in ["input_dataset", "price_dataset"]:
        assert digest(ROOT / manifest[key]) == manifest[key + "_sha256"]
    assert digest(ROOT / manifest["config_path"]) == manifest["config_sha256"]
    inventory(manifest)
    LOGGER.info("Input hashes and original-artifact inventory verified")
    full = pd.read_csv(ROOT / manifest["input_dataset"], low_memory=False)
    prices = pd.read_csv(ROOT / manifest["price_dataset"])
    events = pd.read_csv(ROOT / "data/processed/extracted_events_validated_recovered.csv", low_memory=False)
    articles = pd.read_json(ROOT / "data/raw/cafef_articles.jsonl", lines=True)
    metrics = pd.read_csv(EXPERIMENT / "revision_model_metrics.csv")
    correction = pd.read_csv(ROOT / "reports/results/baseline/revision-v1-clean-20260826-r2_majority_correction.csv")
    checks = verify_metrics(metrics)
    verify_main_table(metrics, correction)
    splits = split_accounting(full, prices, manifest)
    LOGGER.info("Frozen predictions, Table I and chronological splits verified")
    benchmark = benchmark_audit(full, prices)
    duplicate_table = duplicates(events, full, articles)
    sampled = annotation_sample(articles, events)
    cache_files = list((ROOT / "data/cache/llm_extractions").glob("*.txt"))
    cache_ok = 0
    for path in cache_files:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            cache_ok += isinstance(value, dict) and isinstance(value.get("events"), list)
        except (ValueError, UnicodeError):
            pass
    findings = {
        "controlling_experiment": manifest["experiment_id"], "input_hashes_match": True,
        "prediction_checks_passed": len(checks), "table_I_numeric_cells_verified": 105,
        "features": len(manifest["feature_columns"]), "ticker_in_features": "ticker" in manifest["feature_columns"],
        "articles": len(articles), "events": len(events), "modeling_rows": len(full),
        "event_status_counts": events.validation_status.value_counts().to_dict(),
        "event_extraction_methods": events.extraction_method.value_counts().to_dict(),
        "modeling_extraction_methods": full.extraction_method.value_counts().to_dict(),
        "parseable_exright": int(pd.to_datetime(events.ex_right_date, errors="coerce").notna().sum()),
        "cache_files": len(cache_files), "plain_json_events_cache_files": cache_ok,
        "annotation_articles": len(sampled), "annotation_strata": sampled.sampling_stratum.value_counts().to_dict(),
        "annotation_valid_article_coverage": int(sampled.has_valid.eq(True).sum()),
        "annotation_warning_article_coverage": int(sampled.has_warning.eq(True).sum()),
        "benchmark": benchmark,
    }
    (AUDIT / "audit_findings.json").write_text(json.dumps(findings, indent=2), encoding="utf-8")
    t1 = splits[splits.horizon.eq(1)]
    (OUT / "tplus1_diagnostics.md").write_text(
        "# T+1 protocol diagnostics\n\nStatus: RESOLVED (accounting and explanation). No learned T+1 model was trained.\n\n"
        + markdown(t1[["partition", "n", "negative", "positive", "prevalence", "purged", "embargoed", "missing_outcome"]])
        + "\n\nCounts are reproduced from the SHA-256-matched full dataset using the unchanged frozen split. "
        "Early 2024 fits sigmoid calibration; late 2024 selects classification and abstention thresholds. "
        "Calibration-fit contains 22 negative and no positive outcomes. Policy-selection contains 19 negative and three positive outcomes. "
        "Thus only calibration-fit is single-class: the configured sigmoid fit cannot estimate a two-class response, "
        "while the subsequent policy set is small and imbalanced, not single-class. The training-majority baseline remains identifiable. "
        "No 2025-2026 observations are borrowed, no partitions are merged, and no neutral threshold is changed.\n\n"
        "The maximum-horizon session-union guard also excludes final events without a T+10 endpoint, even for T+1. "
        "This is an implemented sample restriction, not missing T+1 labels.\n\n"
        "A future protocol could prespecify a longer, earlier calibration period or fixed uncalibrated thresholds "
        "before accessing a new final test. Applying it to the present test would be exploratory only.\n",
        encoding="utf-8")
    LOGGER.info("%s", json.dumps(findings, indent=2))
    LOGGER.info("Duplicate audit:\n%s", duplicate_table.to_string(index=False))


if __name__ == "__main__":
    main()

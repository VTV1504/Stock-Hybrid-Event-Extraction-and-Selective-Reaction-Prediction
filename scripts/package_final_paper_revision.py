"""Package the final T+1/T+3/T+7/T+10 revision files for paper editing."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "paper_revision_final"

FILES = {
    "revised_paper_draft.md": ROOT / "reports/revised_paper_draft.md",
    "paper_results.md": ROOT / "reports/revision_horizon_t1_t3_t7_t10_paper_results.md",
    "technical_completion_report.md": ROOT / "reports/revision_technical_completion_report.md",
    "evaluation_protocol.md": ROOT / "docs/revision_evaluation_protocol.md",
    "leakage_audit.md": ROOT / "reports/leakage_audit_revision.md",
    "prediction_timestamp_audit.md": ROOT / "reports/prediction_timestamp_audit.md",
    "purged_embargo_split_report.md": ROOT / "reports/purged_embargo_split_report.md",
    "calibration_report.md": ROOT / "reports/calibration_revision.md",
    "selective_prediction_report.md": ROOT / "reports/selective_prediction_revision.md",
    "dataset_accounting.md": ROOT / "reports/dataset_accounting_revision.md",
    "model_metrics.csv": ROOT / "reports/results/baseline/revision_final_metrics.csv",
    "confidence_intervals.csv": ROOT / "reports/results/baseline/revision_final_confidence_intervals.csv",
    "selective_metrics.csv": ROOT / "reports/results/selective_prediction/revision_final_selective_metrics.csv",
    "risk_coverage.csv": ROOT / "reports/results/selective_prediction/revision_final_risk_coverage.csv",
    "paper_table_compact.csv": ROOT / "reports/results/revision_horizons/revision_horizon_paper_table.csv",
    "split_accounting.csv": ROOT / "reports/results/revision_horizons/revision_horizon_split_accounting.csv",
    "horizon_confidence_intervals.csv": ROOT / "reports/results/revision_horizons/revision_horizon_confidence_intervals.csv",
    "horizon_selective_results.csv": ROOT / "reports/results/revision_horizons/revision_horizon_selective_results.csv",
    "paper_experiment_manifest.json": ROOT / "reports/results/revision_horizons/revision_paper_manifest.json",
    "neutral_zone_sensitivity.csv": ROOT / "reports/results/sensitivity/neutral_zone_sensitivity.csv",
    "rolling_origin_tplus3.csv": ROOT / "reports/results/temporal/rolling_origin_tplus3.csv",
    "temporal_distribution_shift.csv": ROOT / "reports/results/temporal/temporal_distribution_shift.csv",
    "robustness_index.csv": ROOT / "reports/results/robustness/revision_robustness_index.csv",
}

FIGURE_DIRECTORIES = {
    "figures/risk_coverage": ROOT / "reports/figures/risk_coverage/revision-paper-final",
    "figures/calibration": ROOT / "reports/figures/calibration/revision-paper-final",
}

FIGURES = {
    "figures/revised_horizon_discrimination.png": ROOT / "reports/figures/revision_horizons/revised_horizon_discrimination.png",
    "figures/rolling_origin_tplus3.png": ROOT / "reports/figures/temporal/rolling_origin_tplus3.png",
}


def sha256(path: Path) -> str:
    """Return a stable SHA-256 digest."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_file(source: Path, relative_destination: str) -> Path:
    """Copy one required artifact, failing if it is missing."""

    if not source.exists():
        raise FileNotFoundError(f"Required paper artifact is missing: {source}")
    destination = OUTPUT / relative_destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination


def main() -> None:
    """Create the deterministic final paper-revision bundle."""

    OUTPUT.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for destination, source in FILES.items():
        copied.append(copy_file(source, destination))
    for destination, source in FIGURES.items():
        copied.append(copy_file(source, destination))
    for destination_directory, source_directory in FIGURE_DIRECTORIES.items():
        if not source_directory.exists():
            raise FileNotFoundError(f"Required figure directory is missing: {source_directory}")
        for source in sorted(source_directory.glob("*.png")):
            copied.append(copy_file(source, f"{destination_directory}/{source.name}"))

    readme = """# Final Paper Revision Bundle

This directory is the authoritative paper-editing bundle for the revised
T+1, T+3, T+7, and T+10 experiments. It contains no T+5 result table or T+5
figure. The immutable original experiment remains elsewhere in the repository
for auditability.

Start with `revised_paper_draft.md` for the full manuscript draft, then use
`paper_results.md` and `paper_table_compact.csv` to verify the reporting tables. Use
`model_metrics.csv` for the complete model table, `confidence_intervals.csv`
for clustered uncertainty, and `selective_metrics.csv` plus
`risk_coverage.csv` for abstention analysis.

Evidence status must be preserved in the paper:

- T+3 and T+10: confirmatory revision-v1 results.
- T+1 learned models: protocol-blocked because calibration partitions are
  single-class; only the majority baseline is descriptive.
- T+7: supplementary post-hoc horizon amendment using the same frozen
  leakage-controlled methodology.

Do not combine this bundle with legacy random-split, test-selected subgroup,
T+5, or earlier 75%-97% claims. LightGBM is not part of the revised baseline
family and is not included.
"""
    readme_path = OUTPUT / "README.md"
    readme_path.write_text(readme, encoding="utf-8")
    copied.append(readme_path)

    rows = [
        {
            "path": path.relative_to(OUTPUT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in sorted(copied)
    ]
    pd.DataFrame(rows).to_csv(OUTPUT / "checksums.csv", index=False)

    print(f"Packaged {len(copied)} files in {OUTPUT}")


if __name__ == "__main__":
    main()

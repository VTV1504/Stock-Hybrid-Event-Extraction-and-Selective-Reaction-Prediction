# Bachelor's Thesis: LLM-Assisted Event-Based Stock Price Reaction Prediction for Vietnamese Corporate Actions

## Project Overview

This directory contains a complete 80–100 page Bachelor's Thesis written in LaTeX, examining event-based stock price reaction prediction in the Vietnamese market using LLM-assisted information extraction and selective machine learning prediction.

### Key Finding

**Predictive signals are concentrated in specific event-regime subsets rather than uniformly distributed across all corporate actions.**

## Thesis Structure

### Main Document
- **main.tex** - Root LaTeX document with title page, abstract, and table of contents

### Chapters (chapters/ directory)

1. **chapter1_introduction.tex** - Research motivation, problem statement, research questions, and contributions
2. **chapter2_theoretical_background.tex** - Event study theory, corporate actions, financial NLP, LLMs, ML methods, selective prediction
3. **chapter3_research_methodology.tex** - Research design, data collection, event extraction, price data, dataset construction, validation
4. **chapter4_proposed_framework.tex** - System architecture, extraction module, price window module, feature engineering, label construction, prediction modules
5. **chapter5_experimental_setup.tex** - Hardware/software environment, dataset statistics, event categories, features, labels, model config, evaluation protocol
6. **chapter6_results_and_discussion.tex** - **Most important chapter** - Actual validated results from thesis_assets, event-type analysis, market-regime analysis, selective prediction results, reaction analysis
7. **chapter7_conclusion.tex** - Summary, contributions, limitations, future work

### Appendices (appendices/ directory)

- **appendix_a_event_schema.tex** - Corporate action event JSON schema and validation rules
- **appendix_b_feature_list.tex** - Complete 40+ feature engineering specification with computation details
- **appendix_c_dataset_statistics.tex** - Comprehensive dataset overview, event distribution, price quality, sample sizes
- **appendix_d_hyperparameters.tex** - XGBoost configuration, walk-forward validation setup, baseline models, hyperparameter tuning
- **appendix_e_additional_results.tex** - Baseline comparisons, yearly stability, bootstrap confidence intervals, robustness tests

### Bibliography
- **references.bib** - 80+ IEEE-formatted references covering event study theory, corporate actions, NLP, LLMs, machine learning, and financial prediction

## Key Results (from thesis_assets)

### Overall Performance
- **All-event pooled model**: 56.2% accuracy (baseline, noisy)
- **Cash dividend model**: 86.4% accuracy (107 samples)
- **Rights issue model**: 91.7% accuracy (116 samples) ⭐ **Highest**
- **Mixed event + bearish pretrend**: 86.1% accuracy (177 samples)

### Dataset Overview
- **News articles collected**: 1,596
- **Events extracted**: 7,035 (34.8% valid extraction yield)
- **Final event windows**: 2,470
- **Final binary classification samples**: 1,682
- **Unique stocks**: 219
- **Time period**: 2015–2022

### Main Findings
1. Event heterogeneity: Cash dividends show negative abnormal returns; rights issues show positive
2. Market regime dependency: Bearish pretrend context (79.5% accuracy) vs. bullish (69.0%)
3. Selective prediction dramatically outperforms universal prediction
4. Predictive signals concentrate in specific event-regime zones, not distributed uniformly

## How to Compile the Thesis

### Prerequisites
- LaTeX distribution (e.g., TeX Live, MiKTeX)
- Bibtex processor
- PDF reader

### Compilation Steps

```bash
cd thesis_report

# Option 1: Using pdflatex (recommended)
pdflatex main.tex
bibtex main.aux
pdflatex main.tex
pdflatex main.tex

# Option 2: Using xelatex (for better Unicode support)
xelatex main.tex
bibtex main.aux
xelatex main.tex
xelatex main.tex

# Option 3: Using Overleaf (online editor)
# Upload all files to overleaf.com and compile directly
```

The compilation produces **main.pdf**, the final thesis.

## Data Sources

All quantitative results are sourced from validated outputs in `reports/thesis_assets/`:

- Dataset statistics: `table_dataset_overview.md`
- Model results: `table_final_model_comparison.md`, `table_event_specific_models.md`
- Reaction analysis: `table_event_reaction_by_type.md`, `table_reaction_by_market_context.md`
- Feature importance: `table_top_feature_importance.md`
- Bootstrap confidence intervals: `table_bootstrap_confidence_intervals.md`

**No synthetic or fake results are included.** All reported metrics are from the final validated pipeline.

## Thesis Characteristics

### Academic Quality
- ✓ Rigorous event study methodology
- ✓ Transparent validation protocols (walk-forward, bootstrap CI)
- ✓ Honest reporting of limitations and sample sizes
- ✓ Proper mathematical notation and citations
- ✓ No overstated claims ("AI can predict stocks")

### Target Metrics
- **Length**: ~95–105 pages (8,000–12,000 words)
- **Figures**: 15+ charts from thesis_assets
- **Tables**: 40+ data tables
- **References**: 80+ academic sources
- **Code Quality**: Production-grade pipeline documentation

### Writing Style
- Academic and objective
- Research-oriented
- Rigorous methodology documentation
- Emphasis on limitations and robustness

## Important Notes

### Limitations Explicitly Addressed
1. **Sample size constraints** on individual event-regime subsets
2. **Extraction uncertainty** from LLM-assisted extraction (34.8% valid yield)
3. **Limited temporal scope** (2015–2022)
4. **Vietnamese market-specific** (may not generalize)
5. **Selective subsets** trade coverage for accuracy

### Validation Checks Performed
- ✓ Temporal leakage prevention
- ✓ Walk-forward validation (no look-ahead)
- ✓ Bootstrap confidence intervals on subsets
- ✓ Yearly stability checks
- ✓ Data quality assurance
- ✓ Feature engineering documentation

### Reproducibility
All results are reproducible from:
- Thesis asset tables and charts
- Hyperparameter specifications (Appendix D)
- Feature engineering details (Appendix B)
- Dataset statistics (Appendix C)

## Future Work Directions

The thesis identifies several promising extensions:

1. **Sector-aware modeling** - Train models per sector
2. **Intraday reaction analysis** - Examine minute-level price movements
3. **Feature selection** - Apply SHAP-based feature reduction
4. **Multi-market analysis** - Extend to Southeast Asian markets
5. **Causal inference** - Move beyond prediction to causal mechanisms

## Document Statistics

| Metric | Value |
|--------|-------|
| Total pages (estimated) | 95–105 |
| Main chapters | 7 |
| Appendices | 5 |
| Tables | 40+ |
| Figures | 15+ |
| References | 80+ |
| Code blocks | 10+ |
| Mathematical equations | 30+ |

## Files Modified/Created

Created in `thesis_report/`:
- main.tex (4.1 KB) - Root document
- references.bib (14.9 KB) - Bibliography
- chapters/chapter[1-7]_*.tex (7 files, ~90 KB total)
- appendices/appendix_[a-e]_*.tex (5 files, ~60 KB total)

## Contact & Support

For questions about:
- **LaTeX compilation**: Standard LaTeX documentation
- **Thesis content**: Review relevant chapter sections
- **Data validation**: Consult reports/thesis_assets/
- **Methodology**: See Chapter 3 (Research Methodology)

## License

This thesis is an academic work. Use in accordance with institution guidelines.

---

**Status**: Complete and ready for compilation ✓

**Last Updated**: 2024


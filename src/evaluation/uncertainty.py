"""Ticker-clustered uncertainty estimates for dependent event samples."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from .metrics import safe_binary_metrics


def ticker_clustered_bootstrap(
    frame: pd.DataFrame,
    probability_column: str,
    target_column: str,
    ticker_column: str,
    classification_threshold: float,
    iterations: int,
    random_seed: int,
    selected_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """Bootstrap whole ticker clusters with replacement using a fixed seed."""

    source = frame.copy()
    if selected_mask is not None:
        source = source.loc[selected_mask].copy()
    tickers = source[ticker_column].dropna().astype(str).unique()
    if source.empty or len(tickers) == 0:
        return pd.DataFrame()
    source_ticker = source[ticker_column].astype(str).to_numpy()
    source_target = source[target_column].astype(int).to_numpy()
    source_probability = source[probability_column].to_numpy(dtype=float)
    cluster_indices = {
        ticker: np.flatnonzero(source_ticker == ticker)
        for ticker in tickers
    }
    rng = np.random.default_rng(random_seed)
    rows = []
    for iteration in range(iterations):
        sampled = rng.choice(tickers, size=len(tickers), replace=True)
        indices = np.concatenate([cluster_indices[ticker] for ticker in sampled])
        metrics = safe_binary_metrics(
            source_target[indices],
            source_probability[indices],
            classification_threshold,
        )
        rows.append({"iteration": iteration, **metrics, "selective_accuracy": metrics["accuracy"], "risk": 1 - metrics["accuracy"]})
    return pd.DataFrame(rows)


def summarize_bootstrap(samples: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Return percentile 95% confidence intervals from bootstrap samples."""

    rows: list[dict[str, Any]] = []
    for metric in metrics:
        values = pd.to_numeric(samples.get(metric), errors="coerce").dropna()
        rows.append(
            {
                "metric": metric,
                "bootstrap_n": len(values),
                "estimate_mean": values.mean() if not values.empty else np.nan,
                "ci_lower_95": values.quantile(0.025) if not values.empty else np.nan,
                "ci_upper_95": values.quantile(0.975) if not values.empty else np.nan,
            }
        )
    return pd.DataFrame(rows)

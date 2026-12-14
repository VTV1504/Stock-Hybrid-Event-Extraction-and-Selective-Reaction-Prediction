"""Validate realism of real OHLCV price data."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate real price data realism.")
    parser.add_argument("--prices", default="data/raw/price_data_real.csv")
    args = parser.parse_args()
    sys.argv = [
        "debug_price_data_realism.py",
        "--prices",
        args.prices,
        "--report",
        "reports/price_data_realism_report.md",
        "--distribution",
        "reports/price_data_return_distribution.csv",
    ]
    module_path = ROOT / "scripts" / "debug_price_data_realism.py"
    spec = importlib.util.spec_from_file_location("debug_price_data_realism", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()


if __name__ == "__main__":
    main()

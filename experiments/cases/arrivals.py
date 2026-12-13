"""Monthly international visitor arrivals as a long panel, one row per market and month.

The SingStat table nests markets under regions by indentation. Only leaf markets become
units, so a region total never sits beside its own members in the panel.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parents[2] / "data/geoanswer_main/new200/source_data/international_visitor_arrivals_by_residence_monthly.csv"


def arrivals_panel() -> pd.DataFrame:
    """Leaf markets x months, with arrivals and log arrivals. Rows (M * T, 5)."""
    raw = pd.read_csv(SOURCE).copy()
    depth = raw["DataSeries"].str.len() - raw["DataSeries"].str.lstrip().str.len()
    leaf = depth.shift(-1, fill_value=0) <= depth  # the next row is not a member of this one
    raw = raw[leaf & (depth > 0)].assign(market=raw["DataSeries"].str.strip())
    long = raw.drop(columns="DataSeries").melt(id_vars="market", var_name="month", value_name="arrivals")
    long["month"] = pd.to_datetime(long["month"], format="%Y%b")
    long["arrivals"] = pd.to_numeric(long["arrivals"].replace("na", np.nan), errors="coerce")
    long = long.dropna(subset=["arrivals"])
    long = long[long["arrivals"] > 0]
    return long.assign(log_arrivals=np.log(long["arrivals"])).reset_index(drop=True)


if __name__ == "__main__":
    p = arrivals_panel()
    print(p.shape, p["market"].nunique(), p["month"].min(), p["month"].max())
    print(sorted(p["market"].unique()))
    c = p[p.market == "China"].set_index("month").sort_index()["arrivals"]
    print(c["2023-01":"2025-03"].to_string())

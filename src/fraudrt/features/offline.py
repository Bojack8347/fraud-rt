"""Offline feature builder: one DuckDB query generated from the FEATURES list.

The boundary and value rules it implements are written at the top of
definitions.py. Every window ends one microsecond before the current row, which
excludes the current event and any event with the same timestamp.
"""

import duckdb
import pandas as pd

from fraudrt.data.splits import REPO_ROOT
from fraudrt.features.definitions import (
    FEATURE_NAMES,
    FEATURES,
    ZERO_WHEN_EMPTY,
    FeatureSpec,
    add_derived,
)

EVENT_COLUMNS = [
    "event_id",
    "event_time",
    "card_id",
    "account_id",
    "P_emaildomain",
    "TransactionAmt",
]


def window_name(spec: FeatureSpec) -> str:
    if spec.window is None:
        return f"w_{spec.entity}_all"
    return f"w_{spec.entity}_{int(spec.window.total_seconds())}s"


def window_sql(spec: FeatureSpec) -> str:
    if spec.window is None:
        start = "UNBOUNDED PRECEDING"
    else:
        start = f"INTERVAL {int(spec.window.total_seconds())} SECOND PRECEDING"
    return (
        f'{window_name(spec)} AS (PARTITION BY "{spec.entity}" ORDER BY event_time '
        f"RANGE BETWEEN {start} AND INTERVAL 1 MICROSECOND PRECEDING)"
    )


def feature_sql(spec: FeatureSpec) -> str:
    w = window_name(spec)
    col = f'"{spec.value_column}"'
    expr = {
        "count": f"COUNT(*) OVER {w}",
        "sum": f"SUM({col}) OVER {w}",
        "mean": f"AVG({col}) OVER {w}",
        "distinct_count": f"COUNT(DISTINCT {col}) OVER {w}",
        "secs_since_prev": f"EPOCH(event_time) - EPOCH(MAX(event_time) OVER {w})",
    }[spec.aggregation]
    if spec.aggregation in ZERO_WHEN_EMPTY:
        expr = f"COALESCE({expr}, 0)"
    return (
        f'CASE WHEN "{spec.entity}" IS NULL THEN NULL '
        f'ELSE CAST({expr} AS DOUBLE) END AS "{spec.name}"'
    )


def build_query(specs: list[FeatureSpec] = FEATURES) -> str:
    selects = ",\n  ".join(feature_sql(s) for s in specs)
    windows = ",\n  ".join(dict.fromkeys(window_sql(s) for s in specs))
    return (
        f'SELECT event_id, "TransactionAmt",\n  {selects}\n'
        f"FROM events\nWINDOW\n  {windows}\nORDER BY event_time, event_id"
    )


def build_offline_features(events: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("events", events[EVENT_COLUMNS])
    features = con.execute(build_query()).df()
    features = add_derived(features, features["TransactionAmt"])
    return features[["event_id", *FEATURE_NAMES]]


if __name__ == "__main__":
    events = pd.read_parquet(
        REPO_ROOT / "data" / "processed" / "transactions.parquet",
        columns=EVENT_COLUMNS,
    )
    features = build_offline_features(events)
    out_dir = REPO_ROOT / "data" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    features.to_parquet(out_dir / "offline.parquet", index=False)
    print(f"wrote {len(features):,} rows, {len(FEATURE_NAMES)} features")

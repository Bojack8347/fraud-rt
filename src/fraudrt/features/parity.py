"""Parity test: the online and offline builders must produce the same features
for the same events.

A fixed slice of events is replayed through the stream and the feature consumer
(the online path), and the offline builder is run on the same slice. Both start
with no history, so every feature should agree.
"""

import sys

import numpy as np
import pandas as pd
import redis

from fraudrt.data.splits import REPO_ROOT, load_config
from fraudrt.features.consumer import consume_features
from fraudrt.features.definitions import FEATURE_NAMES
from fraudrt.features.offline import build_offline_features
from fraudrt.stream.publisher import COLUMNS, publish
from fraudrt.stream.replayer import replay


def select_slice(df: pd.DataFrame, start, n_events: int) -> pd.DataFrame:
    return df[df["event_time"] >= pd.Timestamp(start)].head(n_events)


def compare(
    online: pd.DataFrame, offline: pd.DataFrame, rtol: float = 1e-9, atol: float = 1e-6
) -> pd.DataFrame:
    """Mismatch count and rate per feature, for the events present in both."""
    merged = online.merge(
        offline, on="event_id", suffixes=("_online", "_offline"), validate="one_to_one"
    )
    rows = []
    for name in FEATURE_NAMES:
        a = merged[f"{name}_online"].to_numpy(dtype=float)
        b = merged[f"{name}_offline"].to_numpy(dtype=float)
        bad = ~np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
        rows.append(
            {
                "feature": name,
                "compared": len(merged),
                "mismatches": int(bad.sum()),
                "mismatch_rate": float(bad.mean()) if len(merged) else 0.0,
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cfg = load_config()
    client = redis.Redis(
        host=cfg["redis"]["host"], port=cfg["redis"]["port"], decode_responses=True
    )
    df = pd.read_parquet(
        REPO_ROOT / "data" / "processed" / "transactions.parquet", columns=COLUMNS
    )
    events = select_slice(df, cfg["parity"]["start"], cfg["parity"]["n_events"])
    same_second = int(events.duplicated(["card_id", "event_time"], keep=False).sum())
    print(
        f"slice: {len(events):,} events from {events['event_time'].min()} "
        f"to {events['event_time'].max()}, {same_second} same-second rows"
    )

    streams = cfg["parity"]["streams"]
    client.delete(*streams.values())
    publish(replay(events), client, streams)
    online = consume_features(client, streams["event"])
    offline = build_offline_features(events)

    report = compare(online, offline)
    print(report.to_string(index=False))

    if len(online) != len(events):
        sys.exit(f"FAIL: {len(online)} online rows for {len(events)} events")
    worst = report["mismatch_rate"].max()
    if worst > cfg["parity"]["max_mismatch_rate"]:
        sys.exit(f"FAIL: worst mismatch rate {worst:.6f}")
    print("PASS: online and offline features agree")

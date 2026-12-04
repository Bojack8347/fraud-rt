"""Feature consumer: reads the event stream, computes online features for each
event, and writes the feature vectors to a Parquet log.

It always reads the stream from the beginning, so it clears the feature state
first. That makes a run repeatable.
"""

import pandas as pd
import redis

from fraudrt.data.splits import REPO_ROOT, load_config
from fraudrt.features.definitions import FEATURE_NAMES
from fraudrt.features.online import compute_features, reset_state
from fraudrt.stream.consumer import read_stream


def consume_features(client: redis.Redis, stream: str) -> pd.DataFrame:
    reset_state(client)
    rows = [compute_features(client, event) for event in read_stream(client, stream)]
    return pd.DataFrame(rows, columns=["event_id", *FEATURE_NAMES])


if __name__ == "__main__":
    cfg = load_config()
    client = redis.Redis(
        host=cfg["redis"]["host"], port=cfg["redis"]["port"], decode_responses=True
    )
    features = consume_features(client, cfg["redis"]["streams"]["event"])

    out_path = REPO_ROOT / cfg["features"]["online_log"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(out_path, index=False)
    print(f"wrote {len(features):,} feature vectors to {out_path}")

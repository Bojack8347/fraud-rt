import json
from collections.abc import Iterable

import pandas as pd
import redis

from fraudrt.data.splits import REPO_ROOT, load_config
from fraudrt.stream.replayer import Message, replay

COLUMNS = [
    "event_id", "event_time", "card_id", "account_id", "TransactionAmt", "ProductCD",
    "card1", "card2", "card3", "card4", "card5", "card6", "addr1", "addr2",
    "P_emaildomain", "R_emaildomain", "isFraud",
]


def encode(payload: dict) -> dict:
    present = {k: v for k, v in payload.items() if pd.notna(v)}
    return {"data": json.dumps(present, default=str)}


def publish(messages: Iterable[Message], client: redis.Redis, streams: dict) -> dict:
    counts = {kind: 0 for kind in streams}
    for msg in messages:
        client.xadd(streams[msg.kind], encode(msg.payload))
        counts[msg.kind] += 1
    return counts


if __name__ == "__main__":
    cfg = load_config()
    client = redis.Redis(
        host=cfg["redis"]["host"], port=cfg["redis"]["port"], decode_responses=True
    )
    streams = cfg["redis"]["streams"]
    client.delete(*streams.values())

    df = pd.read_parquet(
        REPO_ROOT / "data" / "processed" / "transactions.parquet", columns=COLUMNS
    )
    messages = replay(
        df,
        label_delay=pd.Timedelta(days=cfg["replay"]["label_delay_days"]),
        start=cfg["replay"]["start"],
        stop=cfg["replay"]["stop"],
    )
    print("published", publish(messages, client, streams))
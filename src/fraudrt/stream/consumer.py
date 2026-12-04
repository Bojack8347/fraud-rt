import json
from collections.abc import Iterator

import redis

from fraudrt.data.splits import load_config


def read_stream(
    client: redis.Redis, stream: str, batch: int = 1000, block_ms: int = 500
) -> Iterator[dict]:
    """Yield each entry's payload from the start of the stream until it runs dry."""
    last = "0"
    while True:
        reply = client.xread({stream: last}, count=batch, block=block_ms)
        if not reply:
            return
        for entry_id, fields in reply[0][1]:
            yield json.loads(fields["data"])
            last = entry_id


def consume(client: redis.Redis, streams: dict, batch: int = 1000,
            block_ms: int = 500) -> dict:
    last = {name: "0" for name in streams.values()}
    kind_of = {name: kind for kind, name in streams.items()}
    counts = {kind: 0 for kind in streams}
    while True:
        reply = client.xread(last, count=batch, block=block_ms)
        if not reply:
            return counts
        for name, entries in reply:
            counts[kind_of[name]] += len(entries)
            last[name] = entries[-1][0]


if __name__ == "__main__":
    cfg = load_config()
    client = redis.Redis(
        host=cfg["redis"]["host"], port=cfg["redis"]["port"], decode_responses=True
    )
    print("consumed", consume(client, cfg["redis"]["streams"]))
import redis

from fraudrt.data.splits import load_config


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
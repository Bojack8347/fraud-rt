"""Online feature builder: the same features as offline.py, one event at a time,
from state kept in Redis sorted sets. Rules are at the top of definitions.py.

State per entity value (for example one card):

- feat:<entity>:<value>        sorted set, score = event time in seconds,
                               member = "<event_id>:<stored value>". Trimmed to
                               the entity's longest window.
- feat:<entity>:<value>:times  sorted set of the two newest distinct event
                               times, kept only where secs_since_prev needs it,
                               because the previous event may be older than the
                               longest window.

Events must arrive in event_time order.
"""

import math
from datetime import UTC, datetime

import redis

from fraudrt.features.definitions import (
    FEATURE_NAMES,
    FEATURES,
    ZERO_WHEN_EMPTY,
    FeatureSpec,
    add_derived,
)

PREFIX = "feat"
NAN = float("nan")


def entity_plan(specs: list[FeatureSpec] = FEATURES) -> dict:
    """What to store per entity: the value kept with each event, how far back
    to keep events, and whether the previous event time is needed."""
    plan = {}
    for spec in specs:
        p = plan.setdefault(
            spec.entity, {"value_column": None, "longest": 0.0, "needs_prev": False}
        )
        if spec.value_column is not None:
            if p["value_column"] not in (None, spec.value_column):
                raise ValueError(f"{spec.entity}: more than one value column")
            p["value_column"] = spec.value_column
        if spec.window is not None:
            p["longest"] = max(p["longest"], spec.window.total_seconds())
        if spec.aggregation == "secs_since_prev":
            p["needs_prev"] = True
    return plan


PLAN = entity_plan()


def to_seconds(event_time) -> float:
    """Seconds since 1970. A time without a zone is read as UTC, never as the
    machine's local time, so windows do not shift when the clocks change."""
    if isinstance(event_time, str):
        event_time = datetime.fromisoformat(event_time)
    if event_time.tzinfo is None:
        event_time = event_time.replace(tzinfo=UTC)
    return event_time.timestamp()


def is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def aggregate(spec: FeatureSpec, t: float, members: list, prev_time) -> float:
    """One feature value from the entity's stored events, all strictly before t."""
    if spec.aggregation == "secs_since_prev":
        return t - prev_time if prev_time is not None else NAN
    start = t - spec.window.total_seconds()
    values = [m.split(":", 1)[1] for m, score in members if score >= start]
    if spec.aggregation == "count":
        return float(len(values))
    if spec.aggregation == "distinct_count":
        return float(len(set(values)))
    if not values:
        return 0.0 if spec.aggregation in ZERO_WHEN_EMPTY else NAN
    numbers = [float(v) for v in values]
    total = math.fsum(numbers)
    return total if spec.aggregation == "sum" else total / len(numbers)


def compute_features(client: redis.Redis, event: dict) -> dict:
    """Read the state as it was before this event, then add the event to it.

    All commands go in one pipeline, so one event costs one round trip. Within
    each entity the reads are queued before the writes, so the event never
    counts itself.
    """
    t = to_seconds(event["event_time"])
    pipe = client.pipeline(transaction=True)
    present = []
    for entity, p in PLAN.items():
        key_value = event.get(entity)
        if is_missing(key_value):
            continue
        present.append(entity)
        key = f"{PREFIX}:{entity}:{key_value}"
        stored = event.get(p["value_column"], "") if p["value_column"] else ""
        # read first
        pipe.zrangebyscore(key, t - p["longest"], f"({t!r}", withscores=True)
        if p["needs_prev"]:
            pipe.zrevrangebyscore(
                f"{key}:times", f"({t!r}", "-inf", start=0, num=1, withscores=True
            )
        # then write
        pipe.zadd(key, {f"{event['event_id']}:{stored}": t})
        pipe.zremrangebyscore(key, "-inf", f"({t - p['longest']!r}")
        if p["needs_prev"]:
            pipe.zadd(f"{key}:times", {repr(t): t})
            pipe.zremrangebyrank(f"{key}:times", 0, -3)
    replies = iter(pipe.execute())

    state = {}
    for entity in present:
        members = next(replies)
        prev_time = None
        if PLAN[entity]["needs_prev"]:
            latest = next(replies)
            prev_time = latest[0][1] if latest else None
        writes = 4 if PLAN[entity]["needs_prev"] else 2
        for _ in range(writes):
            next(replies)
        state[entity] = (members, prev_time)

    features = {}
    for spec in FEATURES:
        if spec.entity not in state:
            features[spec.name] = NAN
        else:
            members, prev_time = state[spec.entity]
            features[spec.name] = aggregate(spec, t, members, prev_time)
    features = add_derived(features, event["TransactionAmt"])
    return {"event_id": event["event_id"], **{n: features[n] for n in FEATURE_NAMES}}


def reset_state(client: redis.Redis) -> int:
    """Delete all feature state. Returns the number of keys removed."""
    keys = list(client.scan_iter(match=f"{PREFIX}:*", count=1000))
    for i in range(0, len(keys), 1000):
        client.delete(*keys[i : i + 1000])
    return len(keys)

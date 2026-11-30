import heapq
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import pandas as pd

LABEL = "isFraud"
DEFAULT_LABEL_DELAY = pd.Timedelta(days=7)


@dataclass(frozen=True)
class Message:
    kind: str
    time: pd.Timestamp
    payload: dict


def _in_window(times: pd.Series, start, stop) -> pd.Series:
    mask = pd.Series(True, index=times.index)
    if start is not None:
        mask &= times >= pd.Timestamp(start)
    if stop is not None:
        mask &= times < pd.Timestamp(stop)
    return mask


def _events(df, start, stop) -> Iterator[Message]:
    rows = df[_in_window(df["event_time"], start, stop)].drop(columns=[LABEL])
    for row in rows.to_dict("records"):
        yield Message("event", row["event_time"], row)


def _labels(df, label_delay, start, stop) -> Iterator[Message]:
    release = df["event_time"] + label_delay
    rows = df[_in_window(release, start, stop)]
    for event_id, event_time, label in zip(
        rows["event_id"], rows["event_time"], rows[LABEL], strict=True
    ):
        yield Message(
            "label", event_time + label_delay, {"event_id": event_id, LABEL: label}
        )


def replay(
    df: pd.DataFrame,
    label_delay: pd.Timedelta = DEFAULT_LABEL_DELAY,
    start=None,
    stop=None,
    speed: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[Message]:
    merged = heapq.merge(
        _labels(df, label_delay, start, stop),
        _events(df, start, stop),
        key=lambda m: m.time,
    )
    clock = None
    for msg in merged:
        if speed is not None and clock is not None:
            sleep((msg.time - clock).total_seconds() / speed)
        clock = msg.time
        yield msg
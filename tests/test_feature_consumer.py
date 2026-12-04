"""End to end: events published to a stream, consumed, and compared with the
offline builder. These tests need Redis (see the `client` fixture in conftest.py)."""

import pandas as pd
from conftest import make_events

from fraudrt.features.consumer import consume_features
from fraudrt.features.offline import build_offline_features
from fraudrt.stream.consumer import read_stream
from fraudrt.stream.publisher import encode

STREAM = "test:events"


def publish_events(client, events: pd.DataFrame) -> None:
    for row in events.to_dict("records"):
        client.xadd(STREAM, encode(row))


def test_read_stream_returns_payloads_in_order(client):
    publish_events(client, make_events())
    payloads = list(read_stream(client, STREAM))
    assert [p["event_id"] for p in payloads] == [1, 2, 3, 4, 5]
    assert "P_emaildomain" not in payloads[2]


def test_stream_to_features_matches_offline(client):
    events = make_events()
    publish_events(client, events)

    online = consume_features(client, STREAM)

    pd.testing.assert_frame_equal(
        online, build_offline_features(events), check_dtype=False
    )


def test_consuming_twice_gives_the_same_result(client):
    publish_events(client, make_events())
    first = consume_features(client, STREAM)
    second = consume_features(client, STREAM)
    pd.testing.assert_frame_equal(first, second)


def test_empty_stream_gives_empty_table(client):
    assert len(consume_features(client, "test:nothing")) == 0

import pandas as pd

from fraudrt.stream.replayer import replay

DELAY = pd.Timedelta(days=2)


def make_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id": [1, 2, 3, 4],
            "event_time": pd.to_datetime(
                ["2018-01-01", "2018-01-02", "2018-01-03", "2018-01-10"]
            ),
            "TransactionAmt": [10.0, 20.0, 30.0, 40.0],
            "isFraud": [0, 1, 0, 0],
        }
    )


def kinds(messages) -> list:
    return [(m.kind, m.payload["event_id"]) for m in messages]


def test_messages_are_in_time_order_with_delayed_labels():
    messages = list(replay(make_frame(), label_delay=DELAY))
    assert kinds(messages) == [
        ("event", 1), ("event", 2), ("label", 1), ("event", 3),
        ("label", 2), ("label", 3), ("event", 4), ("label", 4),
    ]


def test_events_never_carry_the_label():
    for m in replay(make_frame(), label_delay=DELAY):
        if m.kind == "event":
            assert "isFraud" not in m.payload


def test_window_releases_labels_of_earlier_events():
    messages = replay(
        make_frame(), label_delay=DELAY, start="2018-01-02", stop="2018-01-04"
    )
    assert kinds(messages) == [("event", 2), ("label", 1), ("event", 3)]


def test_speed_controls_sleeping():
    naps = []
    list(replay(make_frame(), label_delay=DELAY, stop="2018-01-03",
                speed=86400, sleep=naps.append))
    assert naps == [1.0]
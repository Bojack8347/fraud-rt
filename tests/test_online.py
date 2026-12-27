"""Most of these tests need Redis. The `client` fixture in conftest.py skips them
when it is not running, and uses database 15 so they never touch the stream
data. The to_seconds tests at the end need nothing."""

import math
from datetime import datetime

import pandas as pd
from conftest import make_events

from fraudrt.features.offline import build_offline_features
from fraudrt.features.online import (
    compute_features,
    entity_plan,
    reset_state,
    to_seconds,
)


def first_event() -> dict:
    return make_events().to_dict("records")[0]


def test_plan_is_derived_from_the_feature_list():
    plan = entity_plan()
    assert plan["card_id"] == {
        "value_column": "TransactionAmt",
        "longest": 7 * 24 * 3600.0,
        "needs_prev": True,
    }
    assert plan["P_emaildomain"] == {
        "value_column": "card_id",
        "longest": 24 * 3600.0,
        "needs_prev": False,
    }


def test_online_matches_offline_on_the_hand_case(client):
    events = make_events()
    offline = build_offline_features(events)
    online = pd.DataFrame(
        [compute_features(client, e) for e in events.to_dict("records")]
    )
    pd.testing.assert_frame_equal(online, offline, check_dtype=False)


def test_an_event_does_not_count_itself(client):
    assert compute_features(client, first_event())["card_cnt_1h"] == 0


def test_previous_event_older_than_the_longest_window_is_still_found(client):
    compute_features(client, first_event())
    later = {**first_event(), "event_id": 99, "event_time": "2018-01-31 10:00:00"}
    features = compute_features(client, later)
    assert features["card_cnt_7d"] == 0
    assert features["card_secs_since_prev"] == 30 * 24 * 3600


def test_reset_state_clears_history(client):
    compute_features(client, first_event())
    assert reset_state(client) > 0
    later = {**first_event(), "event_id": 99, "event_time": "2018-01-01 10:30:00"}
    assert compute_features(client, later)["card_cnt_1h"] == 0


def test_missing_email_gives_missing_feature(client):
    event = {**first_event(), "P_emaildomain": None}
    assert math.isnan(compute_features(client, event)["email_distinct_cards_24h"])


def test_to_seconds_reads_text_datetime_and_timestamp_alike():
    expected = to_seconds(datetime(2018, 1, 1, 12, 30))
    assert to_seconds("2018-01-01 12:30:00") == expected
    assert to_seconds(pd.Timestamp("2018-01-01 12:30:00")) == expected


def test_to_seconds_reads_a_time_without_a_zone_as_utc():
    # Fails on a machine outside UTC if local time is used.
    assert to_seconds("1970-01-02 00:00:00") == 86400.0


def test_to_seconds_respects_a_stated_zone():
    assert to_seconds("1970-01-01T19:00:00-05:00") == 86400.0


def test_to_seconds_does_not_follow_local_clock_changes():
    # US clocks moved forward on 2018-03-11; a day must still be 24 hours.
    assert to_seconds("2018-03-11 12:00:00") - to_seconds("2018-03-10 12:00:00") == 86400.0

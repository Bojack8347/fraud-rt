import numpy as np
import pandas as pd

from fraudrt.features.definitions import FEATURE_NAMES
from fraudrt.features.offline import build_offline_features, build_query


def make_events() -> pd.DataFrame:
    # Card A: 10:00, then two events in the same second at 11:00, then 11:30.
    # Card B: one event at 11:45. Event 3 has no email domain.
    return pd.DataFrame(
        {
            "event_id": [1, 2, 3, 4, 5],
            "event_time": pd.to_datetime(
                [
                    "2018-01-01 10:00:00",
                    "2018-01-01 11:00:00",
                    "2018-01-01 11:00:00",
                    "2018-01-01 11:30:00",
                    "2018-01-01 11:45:00",
                ]
            ),
            "card_id": pd.array(["A", "A", "A", "A", "B"], dtype="string"),
            "P_emaildomain": ["x.com", "x.com", None, "x.com", "x.com"],
            "TransactionAmt": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )


def column(name: str) -> list:
    return build_offline_features(make_events())[name].tolist()


def test_output_has_one_row_per_event_and_all_features():
    features = build_offline_features(make_events())
    assert features["event_id"].tolist() == [1, 2, 3, 4, 5]
    assert list(features.columns) == ["event_id", *FEATURE_NAMES]


def test_window_edges_and_same_second_events():
    assert column("card_cnt_1h") == [0, 1, 1, 2, 0]
    assert column("card_amt_sum_1h") == [0, 10, 10, 50, 0]
    assert column("card_cnt_24h") == [0, 1, 1, 3, 0]


def test_empty_window_values():
    np.testing.assert_equal(column("card_amt_mean_7d"), [np.nan, 10, 10, 20, np.nan])
    np.testing.assert_equal(
        column("card_secs_since_prev"), [np.nan, 3600, 3600, 1800, np.nan]
    )


def test_missing_entity_gives_missing_feature():
    np.testing.assert_equal(column("email_distinct_cards_24h"), [0, 1, np.nan, 1, 1])


def test_ratio_uses_the_shared_definition():
    np.testing.assert_equal(column("card_amt_ratio_7d"), [np.nan, 2, 3, 2, np.nan])


def test_query_uses_time_ranges_not_row_counts():
    query = build_query()
    assert "RANGE BETWEEN" in query
    assert "ROWS BETWEEN" not in query

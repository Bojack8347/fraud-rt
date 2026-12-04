import numpy as np
import pandas as pd

from fraudrt.features.definitions import FEATURE_NAMES
from fraudrt.features.parity import compare, select_slice


def make_features(n: int = 4) -> pd.DataFrame:
    table = pd.DataFrame({"event_id": range(1, n + 1)})
    for i, name in enumerate(FEATURE_NAMES):
        table[name] = [float(i + row) for row in range(n)]
    return table


def mismatches(report: pd.DataFrame) -> dict:
    return dict(zip(report["feature"], report["mismatches"], strict=True))


def test_identical_tables_have_no_mismatches():
    report = compare(make_features(), make_features())
    assert report["mismatches"].sum() == 0
    assert list(report["feature"]) == FEATURE_NAMES
    assert (report["compared"] == 4).all()


def test_one_changed_value_is_one_mismatch_in_that_feature_only():
    online = make_features()
    online.loc[2, "card_cnt_1h"] += 1
    found = mismatches(compare(online, make_features()))
    assert found["card_cnt_1h"] == 1
    assert sum(found.values()) == 1


def test_rounding_noise_is_not_a_mismatch():
    online = make_features()
    online["card_amt_sum_7d"] += 1e-12
    assert compare(online, make_features())["mismatches"].sum() == 0


def test_missing_matches_missing_but_not_a_number():
    online, offline = make_features(), make_features()
    online.loc[0, "card_amt_mean_7d"] = np.nan
    offline.loc[0, "card_amt_mean_7d"] = np.nan
    online.loc[1, "card_secs_since_prev"] = np.nan
    found = mismatches(compare(online, offline))
    assert found["card_amt_mean_7d"] == 0
    assert found["card_secs_since_prev"] == 1


def test_rows_are_matched_by_event_id_not_position():
    online = make_features().iloc[::-1].reset_index(drop=True)
    assert compare(online, make_features())["mismatches"].sum() == 0


def test_select_slice_takes_the_first_n_events_from_start():
    df = pd.DataFrame(
        {"event_time": pd.date_range("2018-01-01", periods=10, freq="D")}
    )
    picked = select_slice(df, "2018-01-04", 3)
    assert list(picked["event_time"].dt.day) == [4, 5, 6]

import pandas as pd
import pytest

from fraudrt.data.splits import split_by_time

TRAIN_END = "2018-01-05"
VALID_END = "2018-01-08"
TEST_END = "2018-01-11"


def make_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"event_time": pd.date_range("2018-01-01", periods=10, freq="D")}
    )


def test_no_rows_lost_or_duplicated():
    df = make_frame()
    train, valid, test = split_by_time(df, TRAIN_END, VALID_END, TEST_END)
    assert len(train) + len(valid) + len(test) == len(df)



def test_splits_do_not_overlap_in_time():
    train, valid, test = split_by_time(make_frame(), TRAIN_END, VALID_END, TEST_END)
    assert train["event_time"].max() < valid["event_time"].min()
    assert valid["event_time"].max() < test["event_time"].min()


def test_boundary_row_goes_to_later_split():
    train, valid, _ = split_by_time(make_frame(), TRAIN_END, VALID_END, TEST_END)
    boundary = pd.Timestamp(TRAIN_END)
    assert boundary in valid["event_time"].values
    assert boundary not in train["event_time"].values

def test_bad_boundary_order_is_rejected():
    with pytest.raises(ValueError):
        split_by_time(make_frame(), VALID_END, TRAIN_END, TEST_END)
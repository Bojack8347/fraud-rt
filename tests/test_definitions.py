import math

import pandas as pd
import pytest

from fraudrt.features.definitions import (
    FEATURE_NAMES,
    FEATURES,
    RATIOS,
    WINDOWS,
    FeatureSpec,
    add_derived,
)

KNOWN_COLUMNS = {"card_id", "account_id", "P_emaildomain", "TransactionAmt"}


def test_feature_names_are_unique():
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)


def test_specs_use_known_columns():
    for f in FEATURES:
        assert f.entity in KNOWN_COLUMNS
        assert f.value_column is None or f.value_column in KNOWN_COLUMNS


def test_sum_without_value_column_is_rejected():
    with pytest.raises(ValueError):
        FeatureSpec("x", "card_id", "sum", WINDOWS["1h"])


def test_ratio_for_one_event():
    out = add_derived({"card_amt_mean_7d": 50.0, "acct_amt_mean_7d": 25.0}, 100.0)
    assert out["card_amt_ratio_7d"] == 2.0
    assert out["acct_amt_ratio_7d"] == 4.0
    nan = float("nan")
    out = add_derived({"card_amt_mean_7d": nan, "acct_amt_mean_7d": nan}, 100.0)
    assert math.isnan(out["card_amt_ratio_7d"])
    assert math.isnan(out["acct_amt_ratio_7d"])


def test_ratio_for_a_table_matches_one_event():
    table = pd.DataFrame(
        {
            "card_amt_mean_7d": [50.0, float("nan")],
            "acct_amt_mean_7d": [25.0, float("nan")],
        }
    )
    out = add_derived(table, pd.Series([100.0, 100.0]))
    assert out["card_amt_ratio_7d"].iloc[0] == 2.0
    assert out["acct_amt_ratio_7d"].iloc[0] == 4.0
    assert math.isnan(out["card_amt_ratio_7d"].iloc[1])
    assert math.isnan(out["acct_amt_ratio_7d"].iloc[1])


def test_every_ratio_has_its_mean_feature():
    names = {f.name for f in FEATURES}
    assert set(RATIOS.values()) <= names
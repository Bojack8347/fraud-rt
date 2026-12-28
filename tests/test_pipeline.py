"""Tests for the training pipeline's first three stages. No MLflow is needed:
the register stage is the only one that talks to it."""

import numpy as np
import pandas as pd
import pytest

from fraudrt.features.definitions import FEATURE_NAMES
from fraudrt.features.offline import build_offline_features
from fraudrt.training.pipeline import (
    build_training_set,
    evaluate_model,
    train_model,
    window_bounds,
)

CUTOFF = "2018-03-01"
DELAY = 7  # labels exist for events before 2018-02-22
VALID_DAYS = 10  # validation is 2018-02-12 up to 2018-02-22
FROZEN_FROM = "2018-05-01"


def make_events(n: int = 600) -> pd.DataFrame:
    """One event every three hours from 2018-01-01, for 75 days. Fraud is more
    likely for large amounts, so a model has something to learn."""
    rng = np.random.default_rng(0)
    amount = rng.uniform(1, 500, n).round(2)
    card = rng.integers(0, 20, n)
    return pd.DataFrame(
        {
            "event_id": np.arange(1, n + 1),
            "event_time": pd.date_range("2018-01-01", periods=n, freq="3h"),
            "card_id": pd.array([f"c{c}" for c in card], dtype="string"),
            "account_id": pd.array([f"c{c}_1" for c in card], dtype="string"),
            "TransactionAmt": amount,
            "ProductCD": rng.choice(["W", "C"], n),
            "card1": 1000 + card,
            "card2": 100.0,
            "card3": 150.0,
            "card4": rng.choice(["visa", "mastercard"], n),
            "card5": 226.0,
            "card6": "debit",
            "addr1": 315.0,
            "addr2": 87.0,
            "P_emaildomain": rng.choice(["x.com", "y.com", None], n),
            "R_emaildomain": None,
            "isFraud": (
                rng.uniform(0, 1, n) < np.where(amount > 300, 0.6, 0.05)
            ).astype(int),
        }
    )


def build(events: pd.DataFrame, cutoff: str = CUTOFF):
    return build_training_set(events, cutoff, DELAY, VALID_DAYS, FROZEN_FROM)


def test_window_bounds_for_the_default_cutoff():
    valid_from, labels_until = window_bounds("2018-05-08", 7, 30)

    assert valid_from == pd.Timestamp("2018-04-01")
    assert labels_until == pd.Timestamp("2018-05-01")


def test_train_is_before_validation_and_validation_has_labels():
    train, valid = build(make_events())

    assert train["event_time"].max() < pd.Timestamp("2018-02-12")
    assert valid["event_time"].min() >= pd.Timestamp("2018-02-12")
    assert valid["event_time"].max() < pd.Timestamp("2018-02-22")
    assert len(train) > 0
    assert len(valid) > 0


def test_events_exactly_on_a_boundary():
    events = make_events()
    times = events["event_time"]
    at_valid_from = events.loc[times == pd.Timestamp("2018-02-12"), "event_id"].item()
    at_labels_until = events.loc[times == pd.Timestamp("2018-02-22"), "event_id"].item()

    train, valid = build(events)

    assert at_valid_from in set(valid["event_id"])
    assert at_valid_from not in set(train["event_id"])
    assert at_labels_until not in set(train["event_id"]) | set(valid["event_id"])


def test_events_without_a_label_yet_are_left_out():
    events = make_events()
    recent = events[events["event_time"] >= pd.Timestamp("2018-02-22")]

    train, valid = build(events)

    assert len(recent) > 0
    assert not set(recent["event_id"]) & (
        set(train["event_id"]) | set(valid["event_id"])
    )


def test_a_cutoff_that_reaches_the_frozen_test_is_refused():
    # 2018-05-09 minus 7 days is 2018-05-02, one day into the frozen test.
    with pytest.raises(ValueError, match="frozen test"):
        build(make_events(), cutoff="2018-05-09")


def test_the_latest_allowed_cutoff_is_accepted():
    train, valid = build(make_events(), cutoff="2018-05-08")

    assert len(train) + len(valid) == len(make_events())


def test_features_do_not_depend_on_events_after_the_cutoff():
    """Point in time: building from events before the cut-off gives the same
    features as building from all events. Sums can differ by rounding."""
    events = make_events()
    train, valid = build(events)
    as_of = pd.concat([train, valid]).set_index("event_id")[FEATURE_NAMES]

    full = build_offline_features(events).set_index("event_id")[FEATURE_NAMES]
    full = full.loc[as_of.index]

    for name in FEATURE_NAMES:
        close = np.isclose(
            as_of[name].to_numpy(float),
            full[name].to_numpy(float),
            rtol=1e-9,
            atol=1e-6,
            equal_nan=True,
        )
        assert close.all(), name


def test_train_and_evaluate_stages_run_on_the_built_set():
    train, valid = build(make_events())

    model, categories = train_model(train)
    metrics = evaluate_model(model, categories, valid)

    assert set(categories["ProductCD"]) == {"W", "C"}
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    # Amount drives fraud here, so the model must beat the fraud rate.
    assert metrics["pr_auc"] > valid["isFraud"].mean()

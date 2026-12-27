"""Tests for the scoring steps. They train a tiny model in memory, so they need
no Redis and no MLflow."""

import math

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from fraudrt.features.definitions import FEATURE_NAMES
from fraudrt.serving.model import LoadedModel
from fraudrt.serving.scoring import (
    build_vector,
    category_codes,
    decide,
    default_features,
    loggable,
    reason_codes,
    rules_decision,
    score_event,
)

FEATURES = ["amount", "color", "count"]
CATEGORIES = {"color": ["blue", "green", "red"]}
THRESHOLDS = {"review": 0.25, "block": 0.47}


def make_frame(rows: list[dict]) -> pd.DataFrame:
    """A frame prepared the way training prepares it: fixed column order and
    the categorical column using the fixed category list."""
    X = pd.DataFrame(rows)[FEATURES]
    known = X["color"].where(X["color"].isin(CATEGORIES["color"]))
    X["color"] = pd.Categorical(known, categories=CATEGORIES["color"])
    return X


@pytest.fixture(scope="module")
def model() -> LoadedModel:
    """Fraud is more likely for large amounts, for red, and for high counts."""
    rng = np.random.default_rng(0)
    n = 600
    rows = pd.DataFrame(
        {
            "amount": rng.uniform(1, 500, n),
            "color": rng.choice(CATEGORIES["color"], n),
            "count": rng.integers(0, 10, n).astype(float),
        }
    )
    risk = (
        (rows["amount"] > 300) * 0.4
        + (rows["color"] == "red") * 0.3
        + (rows["count"] > 6) * 0.2
    )
    y = (rng.uniform(0, 1, n) < risk).astype(int)

    classifier = lgb.LGBMClassifier(
        n_estimators=20, min_child_samples=5, random_state=0, verbose=-1
    )
    classifier.fit(make_frame(rows.to_dict("records")), y)
    return LoadedModel(classifier.booster_, "test", FEATURES, ["color"], CATEGORIES)


@pytest.fixture(scope="module")
def codes(model) -> dict:
    return category_codes(model)


def test_category_codes_are_positions_in_the_category_list(codes):
    assert codes == {"color": {"blue": 0, "green": 1, "red": 2}}


def test_vector_follows_the_model_column_order(model, codes):
    # The dictionary is in a different order from FEATURES and has an extra key.
    values = {"count": 3.0, "ignored": "x", "color": "green", "amount": 42.0}

    vector = build_vector(model, codes, values)

    assert vector.shape == (1, 3)
    assert vector[0].tolist() == [42.0, 1.0, 3.0]


def test_known_category_becomes_its_position(model, codes):
    vector = build_vector(model, codes, {"amount": 1.0, "color": "red", "count": 0.0})

    assert vector[0, 1] == 2.0


@pytest.mark.parametrize("color", ["purple", None])
def test_unknown_or_missing_category_becomes_nan(model, codes, color):
    vector = build_vector(model, codes, {"amount": 1.0, "color": color, "count": 0.0})

    assert math.isnan(vector[0, 1])


def test_missing_number_becomes_nan(model, codes):
    # "count" is None and "amount" is absent from the dictionary altogether.
    vector = build_vector(model, codes, {"color": "blue", "count": None})

    assert math.isnan(vector[0, 0])
    assert math.isnan(vector[0, 2])


def test_score_equals_the_pandas_prediction(model, codes):
    """The serving encoding must give the same score as the training encoding."""
    rows = [
        {"amount": 450.0, "color": "red", "count": 8.0},
        {"amount": 20.0, "color": "blue", "count": 1.0},
        {"amount": 320.0, "color": "green", "count": None},
        {"amount": None, "color": "purple", "count": 9.0},
        {"amount": 150.0, "color": None, "count": 4.0},
    ]
    expected = model.booster.predict(make_frame(rows))

    for row, want in zip(rows, expected, strict=True):
        got = model.booster.predict(build_vector(model, codes, row))[0]
        assert got == want


@pytest.mark.parametrize(
    ("score", "decision"),
    [
        (0.0, "allow"),
        (0.2499, "allow"),
        (0.25, "review"),
        (0.4699, "review"),
        (0.47, "block"),
        (1.0, "block"),
    ],
)
def test_decide_uses_the_stricter_decision_on_a_threshold(score, decision):
    assert decide(score, THRESHOLDS) == decision


def test_reason_codes_are_positive_and_sorted(model, codes):
    vector = build_vector(model, codes, {"amount": 450.0, "color": "red", "count": 8.0})

    reasons = reason_codes(model, vector)

    contributions = [r["contribution"] for r in reasons]
    assert 1 <= len(reasons) <= 3
    assert all(c > 0 for c in contributions)
    assert contributions == sorted(contributions, reverse=True)
    assert {r["feature"] for r in reasons} <= set(FEATURES)


def test_reason_codes_respect_top(model, codes):
    vector = build_vector(model, codes, {"amount": 450.0, "color": "red", "count": 8.0})

    assert len(reason_codes(model, vector, top=1)) == 1


def test_low_risk_event_has_no_reason_for_a_feature_that_lowered_the_score(
    model, codes
):
    vector = build_vector(model, codes, {"amount": 20.0, "color": "blue", "count": 1.0})
    contributions = model.booster.predict(vector, pred_contrib=True)[0][:-1]
    lowered = {f for f, c in zip(FEATURES, contributions, strict=True) if c <= 0}

    reasons = reason_codes(model, vector)

    assert lowered
    assert not lowered & {r["feature"] for r in reasons}


def test_score_event_builds_the_whole_response(model, codes):
    # Request fields and online features arrive separately and are merged.
    event = {"event_id": 7, "amount": 450.0, "color": "red"}
    features = {"count": 8.0}

    result = score_event(model, codes, event, features, THRESHOLDS)

    vector = build_vector(model, codes, {**event, **features})
    assert set(result) == {
        "event_id",
        "score",
        "decision",
        "reason_codes",
        "model_version",
        "fallback_used",
    }
    assert result["event_id"] == 7
    assert result["score"] == model.booster.predict(vector)[0]
    assert result["decision"] == decide(result["score"], THRESHOLDS)
    assert result["model_version"] == "test"
    assert result["fallback_used"] is False


def test_loggable_writes_nan_as_none():
    values = {"a": float("nan"), "b": 1.5, "c": 0, "d": "text", "e": None}

    assert loggable(values) == {"a": None, "b": 1.5, "c": 0, "d": "text", "e": None}


def test_score_event_passes_the_fallback_flag_through(model, codes):
    event = {"event_id": 7, "amount": 450.0, "color": "red"}

    result = score_event(model, codes, event, {}, THRESHOLDS, fallback_used=True)

    assert result["fallback_used"] is True


def test_default_features_are_all_unknown():
    features = default_features()

    assert list(features) == FEATURE_NAMES
    assert all(math.isnan(v) for v in features.values())


@pytest.mark.parametrize(
    ("amount", "decision"),
    [(499.99, "allow"), (500.0, "review"), (9000.0, "review")],
)
def test_rules_decision_reviews_from_the_amount_up(amount, decision):
    event = {"event_id": 7, "TransactionAmt": amount}

    result = rules_decision(event, {"review_amount": 500.0}, "3")

    assert result == {
        "event_id": 7,
        "score": None,
        "decision": decision,
        "reason_codes": [],
        "model_version": "3",
        "fallback_used": True,
    }

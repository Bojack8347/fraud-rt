import pytest
from pydantic import ValidationError

from fraudrt.features.online import is_missing, to_seconds
from fraudrt.serving.schemas import ScoreRequest, ScoreResponse


def valid_payload() -> dict:
    return {
        "event_id": 2988999,
        "event_time": "2017-12-02 15:17:27",
        "card_id": "1546_494",
        "account_id": "1546_494_-116",
        "TransactionAmt": 30.0,
        "ProductCD": "W",
        "card1": 1546,
        "P_emaildomain": "gmail.com",
    }


def valid_response() -> dict:
    return {
        "event_id": 2988999,
        "score": 0.12,
        "decision": "review",
        "reason_codes": [{"feature": "acct_cnt_1h", "contribution": 0.8}],
        "model_version": "3",
        "fallback_used": False,
    }


def test_valid_payload_parses_and_optional_fields_default_to_none():
    request = ScoreRequest.model_validate(valid_payload())
    assert request.TransactionAmt == 30.0
    assert request.R_emaildomain is None


def test_negative_amount_is_rejected():
    with pytest.raises(ValidationError):
        ScoreRequest.model_validate({**valid_payload(), "TransactionAmt": -5})


def test_missing_required_field_is_rejected():
    payload = valid_payload()
    del payload["event_id"]
    with pytest.raises(ValidationError):
        ScoreRequest.model_validate(payload)


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError):
        ScoreRequest.model_validate({**valid_payload(), "transactionAmt": 5})


def test_unparseable_time_is_rejected():
    with pytest.raises(ValidationError):
        ScoreRequest.model_validate({**valid_payload(), "event_time": "yesterday"})


def test_request_works_as_an_event_for_the_online_builder():
    event = ScoreRequest.model_validate(valid_payload()).model_dump()
    assert to_seconds(event["event_time"]) == to_seconds("2017-12-02 15:17:27")
    assert is_missing(event["R_emaildomain"])
    assert not is_missing(event["P_emaildomain"])


def test_valid_response_is_accepted():
    response = ScoreResponse(**valid_response())
    assert response.decision == "review"
    assert response.reason_codes[0].feature == "acct_cnt_1h"


def test_response_without_a_score_is_accepted():
    # A rules-only decision has no model score.
    response = ScoreResponse(**{**valid_response(), "score": None})
    assert response.score is None


def test_score_out_of_range_is_rejected():
    with pytest.raises(ValidationError):
        ScoreResponse(**{**valid_response(), "score": 1.5})


def test_unknown_decision_is_rejected():
    with pytest.raises(ValidationError):
        ScoreResponse(**{**valid_response(), "decision": "maybe"})


def test_more_than_three_reason_codes_are_rejected():
    codes = [{"feature": f"f{i}", "contribution": 0.1} for i in range(4)]
    with pytest.raises(ValidationError):
        ScoreResponse(**{**valid_response(), "reason_codes": codes})

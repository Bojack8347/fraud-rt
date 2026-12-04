"""Shared test helpers. Pytest loads the fixtures in this file automatically."""

import pandas as pd
import pytest
import redis
from redis.backoff import NoBackoff
from redis.retry import Retry


@pytest.fixture
def client():
    """A Redis client on database 15, emptied before and after each test.

    Tests that use it skip when Redis is not running. Database 15 keeps them
    away from the stream data in database 0.
    """
    # No retries, so the tests skip at once when Redis is down.
    c = redis.Redis(
        host="127.0.0.1",
        port=6379,
        db=15,
        decode_responses=True,
        retry=Retry(NoBackoff(), 0),
    )
    try:
        c.ping()
    except redis.ConnectionError:
        pytest.skip("Redis is not running: docker compose up -d redis")
    c.flushdb()
    yield c
    c.flushdb()


def make_events() -> pd.DataFrame:
    """The hand-worked case used by the offline, online and consumer tests.

    Card A: 10:00, then two events in the same second at 11:00, then 11:30.
    Card B: one event at 11:45. Event 3 has no email domain.
    Card A is two accounts: A1 made the first three events and A2 the fourth.
    """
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
            "account_id": pd.array(["A1", "A1", "A1", "A2", "B1"], dtype="string"),
            "P_emaildomain": ["x.com", "x.com", None, "x.com", "x.com"],
            "TransactionAmt": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )

import json

import pandas as pd

from fraudrt.stream.publisher import encode


def test_encode_drops_missing_values_and_keeps_the_rest():
    payload = {
        "event_id": 1,
        "event_time": pd.Timestamp("2018-01-01"),
        "addr1": float("nan"),
        "P_emaildomain": None,
    }
    data = json.loads(encode(payload)["data"])
    assert data == {"event_id": 1, "event_time": "2018-01-01 00:00:00"}
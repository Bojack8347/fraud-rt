import pandas as pd
import pandera.pandas as pa
import pytest

from fraudrt.data.schema import validate_transactions


def make_valid_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id": [1, 2, 3],
            "event_time": pd.to_datetime(
                ["2018-01-01 00:00:00", "2018-01-01 00:00:05", "2018-01-02 12:00:00"]
            ).astype("datetime64[us]"),
            "card_id": pd.array(["100_315", "200_NA", "100_315"], dtype="string"),
            "account_id": pd.array(
                ["100_315_12", "200_NA_NA", "100_315_12"], dtype="string"
            ),
            "TransactionAmt": [68.5, 29.0, 59.0],
            "isFraud": [0, 1, 0],
            "ProductCD": ["W", "C", "W"],
            "card1": [100, 200, 100],
            "addr1": [315.0, None, 315.0],
            "P_emaildomain": ["gmail.com", None, "yahoo.com"],
        }
    )


def test_valid_frame_passes():
    validate_transactions(make_valid_frame())


def test_negative_amount_is_rejected():
    df = make_valid_frame()
    df.loc[0, "TransactionAmt"] = -1.0
    with pytest.raises(pa.errors.SchemaErrors):
        validate_transactions(df)


def test_invalid_label_is_rejected():
    df = make_valid_frame()
    df.loc[0, "isFraud"] = 2
    with pytest.raises(pa.errors.SchemaErrors):
        validate_transactions(df)



def test_null_card_id_is_rejected():
    df = make_valid_frame()
    df.loc[0, "card_id"] = pd.NA
    with pytest.raises(pa.errors.SchemaErrors):
        validate_transactions(df)

def test_missing_column_is_rejected():

    df = make_valid_frame().drop(columns=["card_id"])
    with pytest.raises(pa.errors.SchemaErrors):
        validate_transactions(df)

def test_unsorted_frame_is_rejected():

    df = make_valid_frame().iloc[::-1].reset_index(drop=True)
    with pytest.raises(pa.errors.SchemaErrors):
        validate_transactions(df)
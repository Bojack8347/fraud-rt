import pandas as pd
import pandera.pandas as pa

TRANSACTION_SCHEMA = pa.DataFrameSchema(
    {
        "event_id": pa.Column("int64", unique=True, nullable=False),
        "event_time": pa.Column("datetime64[us]", nullable=False),
        "card_id": pa.Column("string", nullable=False),
        "account_id": pa.Column("string", nullable=False),
        "TransactionAmt": pa.Column("float64", pa.Check.gt(0), nullable=False),
        "isFraud": pa.Column("int64", pa.Check.isin([0, 1]), nullable=False),
        "ProductCD": pa.Column(str, nullable=False),
        "card1": pa.Column("int64", nullable=False),
        "addr1": pa.Column("float64", nullable=True),
        "P_emaildomain": pa.Column(str, nullable=True),
    },
    checks=pa.Check(
        lambda df: df["event_time"].is_monotonic_increasing,
        error="not sorted by event_time",
    ),
    strict=False,
)

def validate_transactions(df: pd.DataFrame) -> pd.DataFrame:
    return TRANSACTION_SCHEMA.validate(df, lazy=True)
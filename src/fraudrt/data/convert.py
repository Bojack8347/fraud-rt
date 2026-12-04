from pathlib import Path

import pandas as pd

from fraudrt.data.schema import validate_transactions

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

### read csv and convert to parquet

def convert_csv_to_parquet(input_file_path: Path, output_file: Path) -> None:
    """
    Convert a CSV file to Parquet format.

    Args:
        input_file_path (Path): Path to the input CSV file.
        output_file (Path): Path to the output Parquet file.
    """
    # Read both files into pandas DataFrames
    transactions = pd.read_csv(input_file_path / "train_transaction.csv")
    identity = pd.read_csv(input_file_path / "train_identity.csv")


    # Left join identity onto transactions
    #how="left" keeps every transaction. Only about a quarter of them have an identity row, so an inner join would silently throw away most of your data.
    #validate="one_to_one" makes pandas raise an error if TransactionID is duplicated on either side, which would otherwise multiply rows

    df = transactions.merge(identity, on="TransactionID", how="left", validate="one_to_one")

    # Add event time
    BASE_DATE = pd.Timestamp("2017-12-01")
    df["event_time"] = BASE_DATE + pd.to_timedelta(df["TransactionDT"], unit="s")

    # Add card_id and event_id

    addr1 = df["addr1"].astype("Int64").astype("string").fillna("NA")
    df["card_id"] = df["card1"].astype("string") + "_" + addr1
    df["event_id"] = df["TransactionID"]

    # Add account_id, a finer key than card_id. D1 appears to count the days
    # since the card was first seen, so (transaction day - D1) is the same for
    # every event of one card and separates cards that share card1 and addr1.
    # This reading of D1 is inferred from the data; the dataset does not document it.
    day = df["TransactionDT"] // 86400
    start_day = (day - df["D1"]).astype("Int64").astype("string").fillna("NA")
    df["account_id"] = df["card_id"] + "_" + start_day


    # Sort by time and Convert the DataFrame to Parquet format
    df = df.sort_values(["event_time", "TransactionID"]).reset_index(drop=True)
    validate_transactions(df)
    output_file.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_file/ "transactions.parquet", engine="pyarrow", index=False)


if __name__ == "__main__":
    # Example usage
    input_path = RAW_DIR
    output_path = PROCESSED_DIR 
    convert_csv_to_parquet(input_path, output_path)
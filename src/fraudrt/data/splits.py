from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO_ROOT / "configs" / "local.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def split_by_time(df, train_end, valid_end, test_end):
    train_end, valid_end, test_end = (
        pd.Timestamp(t) for t in (train_end, valid_end, test_end)
    )
    if not train_end < valid_end < test_end:
        raise ValueError("boundaries must satisfy train_end < valid_end < test_end")

    t = df["event_time"]
    train = df[t < train_end]
    valid = df[(t >= train_end) & (t < valid_end)]
    test = df[(t >= valid_end) & (t < test_end)]
    return train, valid, test


if __name__ == "__main__":
    cfg = load_config()["splits"]
    df = pd.read_parquet(
        REPO_ROOT / "data" / "processed" / "transactions.parquet",
        columns=["event_time", "isFraud"],
    )
    for name, part in zip(["train", "valid", "test"], split_by_time(df, **cfg)):
        print(
            f"{name:5s} rows={len(part):>7,} fraud_rate={part['isFraud'].mean():.4f} "
            f"from={part['event_time'].min()} to={part['event_time'].max()}"
        )
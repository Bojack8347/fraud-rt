import lightgbm as lgb
import mlflow
import pandas as pd

from fraudrt.data.splits import REPO_ROOT, load_config, split_by_time
from fraudrt.training.metrics import evaluate, format_metrics

NUMERIC = ["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2"]
CATEGORICAL = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]
FEATURES = NUMERIC + CATEGORICAL
LABEL = "isFraud"


def fit_categories(train: pd.DataFrame) -> dict:
    return {c: train[c].dropna().unique().tolist() for c in CATEGORICAL}


def prepare(df: pd.DataFrame, categories: dict, columns: list[str] = FEATURES):
    X = df[columns].copy()
    for c in CATEGORICAL:
        if c in columns:
            known = X[c].where(X[c].isin(categories[c]))
            X[c] = pd.Categorical(known, categories=categories[c])
    return X, df[LABEL]

def train_baseline(X_train, y_train) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(random_state=42, verbose=-1)
    model.fit(X_train, y_train)
    return model

if __name__ == "__main__":
    cfg = load_config()["splits"]
    df = pd.read_parquet(
        REPO_ROOT / "data" / "processed" / "transactions.parquet",
        columns=["event_time", LABEL] + FEATURES,
    )
    train, valid, test = split_by_time(df, **cfg)

    categories = fit_categories(train)
    X_train, y_train = prepare(train, categories)
    X_valid, y_valid = prepare(valid, categories)

    model = train_baseline(X_train, y_train)
    X_test, y_test = prepare(test, categories)


    mlflow_cfg = load_config()["mlflow"]
    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment"])

    with mlflow.start_run(run_name="lightgbm-baseline"):
        mlflow.log_params(model.get_params())
        mlflow.log_params(cfg)
        mlflow.log_param("features", ",".join(FEATURES))
        mlflow.log_dict(categories, "categories.json")

        for name, X, y in [("valid", X_valid, y_valid), ("test", X_test, y_test)]:
            metrics = evaluate(y, model.predict_proba(X)[:, 1])
            print(format_metrics(name, metrics))
            mlflow.log_metrics({f"{name}_{k}": v for k, v in metrics.items()})

        mlflow.lightgbm.log_model(model, name="model")
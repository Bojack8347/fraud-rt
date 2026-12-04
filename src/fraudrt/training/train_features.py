"""Train the untuned model on raw columns and on raw plus engineered features,
and compare on validation. The frozen test is not touched here.

Each feature set is trained once with the default settings, and three more times
with random row and column sampling. The default model is fully deterministic,
so the sampled runs are what show how much a score moves by chance.
"""

import lightgbm as lgb
import mlflow
import pandas as pd

from fraudrt.data.splits import REPO_ROOT, load_config, split_by_time
from fraudrt.features.definitions import FEATURE_NAMES
from fraudrt.training.baseline import FEATURES as RAW_FEATURES
from fraudrt.training.baseline import LABEL, fit_categories, prepare
from fraudrt.training.metrics import evaluate, format_metrics

CARD = [n for n in FEATURE_NAMES if n.startswith("card_")]
ACCOUNT = [n for n in FEATURE_NAMES if n.startswith("acct_")]
EMAIL = [n for n in FEATURE_NAMES if n.startswith("email_")]

FEATURE_SETS = {
    "raw": RAW_FEATURES,
    "raw+card": RAW_FEATURES + CARD,
    "raw+card+email": RAW_FEATURES + CARD + EMAIL,
    "raw+account": RAW_FEATURES + ACCOUNT,
    "raw+card+account": RAW_FEATURES + CARD + ACCOUNT,
    "raw+all": RAW_FEATURES + FEATURE_NAMES,
}
SEEDS = [0, 1, 2]


def load_table() -> pd.DataFrame:
    """Raw columns joined to the offline features, one row per event.

    The features were built over the whole dataset, then joined and split by
    time. That does not leak: each feature only looks at events strictly before
    its own event.
    """
    events = pd.read_parquet(
        REPO_ROOT / "data" / "processed" / "transactions.parquet",
        columns=["event_id", "event_time", LABEL, *RAW_FEATURES],
    )
    features = pd.read_parquet(REPO_ROOT / "data" / "features" / "offline.parquet")
    return events.merge(features, on="event_id", how="left", validate="one_to_one")


def seeded_pr_aucs(X_train, y_train, X_valid, y_valid) -> list[float]:
    scores = []
    for seed in SEEDS:
        model = lgb.LGBMClassifier(
            random_state=seed,
            verbose=-1,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
        ).fit(X_train, y_train)
        scores.append(evaluate(y_valid, model.predict_proba(X_valid)[:, 1])["pr_auc"])
    return scores


if __name__ == "__main__":
    cfg = load_config()
    train, valid, _ = split_by_time(load_table(), **cfg["splits"])
    categories = fit_categories(train)

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])

    for name, columns in FEATURE_SETS.items():
        X_train, y_train = prepare(train, categories, columns)
        X_valid, y_valid = prepare(valid, categories, columns)
        model = lgb.LGBMClassifier(random_state=42, verbose=-1).fit(X_train, y_train)
        metrics = evaluate(y_valid, model.predict_proba(X_valid)[:, 1])
        seeded = seeded_pr_aucs(X_train, y_train, X_valid, y_valid)

        print(
            f"{name:17s}",
            format_metrics("valid", metrics),
            f" seeded PR-AUC {min(seeded):.4f} to {max(seeded):.4f}",
        )
        with mlflow.start_run(run_name=f"lightgbm-{name}"):
            mlflow.log_params(cfg["splits"])
            mlflow.log_param("feature_set", name)
            mlflow.log_param("n_features", len(columns))
            mlflow.log_dict({"features": columns}, "features.json")
            mlflow.log_metrics({f"valid_{k}": v for k, v in metrics.items()})
            mlflow.log_metrics(
                {
                    "valid_pr_auc_seeded_min": min(seeded),
                    "valid_pr_auc_seeded_max": max(seeded),
                }
            )

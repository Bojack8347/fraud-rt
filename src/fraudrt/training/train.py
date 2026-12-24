""" Train the model on the chosen feature set and register it in MLflow """


import lightgbm as lgb
import mlflow
from mlflow import MlflowClient

from fraudrt.data.splits import load_config, split_by_time
from fraudrt.training.baseline import CATEGORICAL, fit_categories, prepare
from fraudrt.training.metrics import evaluate, format_metrics
from fraudrt.training.train_features import ACCOUNT, RAW_FEATURES, load_table

COLUMNS=RAW_FEATURES+ACCOUNT 
METADATA_FILE="model_metadata.json"

if __name__=="__main__":
    cfg=load_config()
    train,valid,_=split_by_time(load_table(),**cfg["splits"])
    categories=fit_categories(train)
    X_train,y_train=prepare(train,categories,COLUMNS)
    X_valid,y_valid=prepare(valid,categories,COLUMNS)

    model=lgb.LGBMClassifier(random_state=42, verbose=-1).fit(X_train,y_train)
    metrics=evaluate(y_valid,model.predict_proba(X_valid)[:,1])
    print(format_metrics("valid",metrics))

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])

    name,alias=cfg["model"]["name"],cfg["model"]["alias"]

    with mlflow.start_run(run_name="train"):
        mlflow.log_params(cfg["splits"])
        mlflow.log_metrics({f"valid_{k}": v for k,v in metrics.items()})
        mlflow.log_dict(
            {
                "features":COLUMNS,
                "categorical": [c for c in CATEGORICAL if c in COLUMNS],
                "categories": categories,
            },
            METADATA_FILE,
        )
        info=mlflow.lightgbm.log_model(model,name="model",registered_model_name=name)

    version=info.registered_model_version
    MlflowClient().set_registered_model_alias(name,alias,version)
    print(f"registered {name} version {version} with alias {alias}")
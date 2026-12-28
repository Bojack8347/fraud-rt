import argparse

import lightgbm as lgb
import mlflow
import pandas as pd
from mlflow import MlflowClient

from fraudrt.data.splits import REPO_ROOT, load_config
from fraudrt.features.offline import build_offline_features
from fraudrt.serving.model import METADATA_FILE
from fraudrt.training.baseline import CATEGORICAL, fit_categories, prepare
from fraudrt.training.metrics import evaluate, format_metrics
from fraudrt.training.train_features import ACCOUNT, RAW_FEATURES

COLUMNS=RAW_FEATURES+ACCOUNT 

def window_bounds(cutoff, label_delay_days:int,valid_days:int):
    labels_until =pd.Timestamp(cutoff)-pd.Timedelta(days=label_delay_days)
    valid_from=labels_until -pd.Timedelta(days=valid_days)
    return valid_from, labels_until


def build_training_set(events,cutoff,label_delay_days,valid_days,frozen_from):
    valid_from, labels_until= window_bounds(cutoff,label_delay_days, valid_days)
    if labels_until > pd.Timestamp(frozen_from):
        raise ValueError(f"labels up to {labels_until} would use the frozen test set")
    known=events[events["event_time"]<pd.Timestamp(cutoff)]
    features=build_offline_features(known)
    table=known.merge(features, on="event_id",validate="one_to_one")

    t=table["event_time"]
    return table[t<valid_from],table[(t>=valid_from)&(t<labels_until)]



def train_model(train):
    categories=fit_categories(train)
    X,y=prepare(train,categories,COLUMNS)

    model=lgb.LGBMClassifier(random_state=42,verbose=-1).fit(X,y)

    return model, categories 

def evaluate_model(model,categories,valid)-> dict:
    X,y=prepare(valid,categories,COLUMNS)
    return evaluate(y,model.predict_proba(X)[:,1])


def register_model(model,categories,metrics,params,cfg)->str:
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])

    name=cfg["model"]["name"]

    with mlflow.start_run(run_name="pipeline"):
        mlflow.log_params(params)
        mlflow.log_metrics({f"valid_{k}": v for k, v in metrics.items()})
        mlflow.log_dict(
            {
                "features":COLUMNS,
                "categorical": [c for c in CATEGORICAL if c in COLUMNS],
                "categories":categories,

            },
            METADATA_FILE,
        )
        info=mlflow.lightgbm.log_model(model,name="model",registered_model_name=name)
    version=info.registered_model_version 
    MlflowClient().set_registered_model_alias(
        name,cfg["model"]["challenger_alias"],version
    )
    return version 


if __name__=="__main__":
    cfg=load_config()
    parser=argparse.ArgumentParser()
    parser.add_argument("--cutoff",default=cfg["training"]["cutoff"])
    cutoff=parser.parse_args().cutoff 
    delay=cfg["replay"]["label_delay_days"]
    valid_days=cfg["training"]["valid_days"]

    events=pd.read_parquet(REPO_ROOT/"data"/"processed"/"transactions.parquet")
    train,valid=build_training_set(
        events,cutoff,delay,valid_days,cfg["splits"]["valid_end"]
    )
    print(f"1/4 built : {len(train):,} train rows, {len(valid):,} validation rows ")

    model,categories=train_model(train)
    print("2/4 trained")

    metrics=evaluate_model(model,categories,valid)

    print("3/4", format_metrics("valid",metrics))

    params={"cutoff": cutoff, "label_delay_days":delay, "valid_days": valid_days}

    version=register_model(model,categories,metrics, params,cfg)

    print(f"4/4 registered version {version} as {cfg['model']['challenger_alias']}")
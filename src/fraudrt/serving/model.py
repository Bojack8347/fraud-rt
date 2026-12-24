""" Loads the registered model and the metadata needed to build its input """

from dataclasses import dataclass

import lightgbm as lgb
import mlflow
from mlflow import MlflowClient

METADATA_FILE = "model_metadata.json"
@dataclass(frozen=True)
class LoadedModel:
    booster:lgb.Booster 
    version:str 
    features: list[str]
    categorical : list[str]
    categories: dict[str,list[str]]


def load_model(tracking_uri:str,name:str,alias:str)-> LoadedModel:
    mlflow.set_tracking_uri(tracking_uri)
    version=MlflowClient(tracking_uri).get_model_version_by_alias(name,alias)
    booster=mlflow.lightgbm.load_model(f"models:/{name}@{alias}").booster_
    meta=mlflow.artifacts.load_dict(f"runs:/{version.run_id}/{METADATA_FILE}")

    if booster.feature_name() !=meta["features"]:
        raise ValueError("model columns differ from the logged feature list")

    return LoadedModel(
        booster,str(version.version),meta["features"],
        meta["categorical"],meta["categories"],
    )
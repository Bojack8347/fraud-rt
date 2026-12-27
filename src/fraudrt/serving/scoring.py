"""The scoring steps between a validated request and a response. Pure functions: no Redis, no MLflow no web framework"""

import math

import numpy as np

from fraudrt.features.definitions import FEATURE_NAMES
from fraudrt.serving.model import LoadedModel


def category_codes(model:LoadedModel)-> dict[str,dict[str,int]]:
    return {
        name: {value: i for i, value in enumerate(model.categories[name])}
        for name in model.categorical 
    }


def build_vector(model:LoadedModel, codes:dict, values:dict)-> np.ndarray:
    row=np.full((1,len(model.features)),np.nan)

    for j, name in enumerate(model.features):
        value=values.get(name)
        if value is None:
            continue
        if name in codes:
            row[0,j]=codes[name].get(value,np.nan)

        else:
            row[0,j]=value 

    return row 



def decide(score:float,thresholds:dict) -> str:
    if score>=thresholds["block"]:
        return "block"

    if score>=thresholds["review"]:
        return "review"

    return "allow"


def reason_codes(model:LoadedModel,vector:np.ndarray,top:int=3)-> list[dict]:
    contributions =model.booster.predict(vector,pred_contrib=True)[0][:-1]

    order=np.argsort(contributions)[::-1][:top]

    return [
        {"feature":model.features[j],"contribution":float(contributions[j])}
        for j in order 
        if contributions[j]>0
    ]

def score_event(
    model:LoadedModel, codes:dict,event:dict,features:dict,thresholds:dict,
    fallback_used:bool=False,
)-> dict:
    vector =build_vector(model,codes,{**event,**features})
    score=float(model.booster.predict(vector)[0])
    return{
        "event_id":event["event_id"],
        "score":score,
        "decision":decide(score,thresholds),
        "reason_codes":reason_codes(model,vector),
        "model_version":model.version,
        "fallback_used":fallback_used,
    }


def default_features() -> dict:
    """Used when the feature store cannot be read: every online feature unknown."""
    return dict.fromkeys(FEATURE_NAMES, float("nan"))


def rules_decision(event: dict, rules: dict, model_version: str) -> dict:
    """Used when the model fails: decide from the amount alone. It never blocks."""
    decision = "review" if event["TransactionAmt"] >= rules["review_amount"] else "allow"
    return {
        "event_id": event["event_id"],
        "score": None,
        "decision": decision,
        "reason_codes": [],
        "model_version": model_version,
        "fallback_used": True,
    }


def loggable(values: dict) -> dict:
    """NaN is not valid JSON, so it is written as null."""
    return {
        k: None if isinstance(v, float) and math.isnan(v) else v
        for k, v in values.items()
    }
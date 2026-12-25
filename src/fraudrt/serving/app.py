"""The scoring API. The model is loaded once, when the process starts."""
import json  
import logging 
from contextlib import asynccontextmanager

import redis
from fastapi import FastAPI,Request

from fraudrt.data.splits import REPO_ROOT, load_config
from fraudrt.features.online import compute_features
from fraudrt.serving.model import load_model
from fraudrt.serving.schemas import ScoreRequest, ScoreResponse
from fraudrt.serving.scoring import category_codes, loggable, score_event

score_log=logging.getLogger("fraudrt.scores")

@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    app.state.model = load_model(
        cfg["mlflow"]["tracking_uri"], cfg["model"]["name"], cfg["model"]["alias"]
    )
    app.state.codes=category_codes(app.state.model)
    app.state.redis=redis.Redis(
        host=cfg["redis"]["host"],port=cfg["redis"]["port"],decode_responses=True
    )
    app.state.thresholds=cfg["serving"]["thresholds"]

    log_path=REPO_ROOT/cfg["serving"]["score_log"]
    log_path.parent.mkdir(parents=True,exist_ok=True)
    handler=logging.FileHandler(log_path)
    handler.setFormatter(logging.Formatter("%(message)s"))
    score_log.addHandler(handler)
    score_log.setLevel(logging.INFO)
    score_log.propagate=False 

    yield
    score_log.removeHandler(handler)
    handler.close()


app = FastAPI(title="fraud-rt", lifespan=lifespan)


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": app.state.model.version}

@app.post("/score",response_model=ScoreResponse)
def score(body:ScoreRequest,request:Request):
    state=request.app.state 
    event=body.model_dump()
    features=compute_features(state.redis,event)
    result=score_event(state.model,state.codes,event,features,state.thresholds)

    score_log.info(
        json.dumps(
            {
                "request":body.model_dump(mode="json"),
                "features":loggable(features),
                **result,
            }
        )
    )
    return result
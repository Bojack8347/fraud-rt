"""The scoring API. The model is loaded once, when the process starts."""
import json
import logging
from collections import Counter
from contextlib import asynccontextmanager

import redis
from fastapi import FastAPI, Request
from redis.backoff import NoBackoff
from redis.retry import Retry

from fraudrt.data.splits import REPO_ROOT, load_config
from fraudrt.features.online import compute_features
from fraudrt.serving.model import load_model
from fraudrt.serving.schemas import ScoreRequest, ScoreResponse
from fraudrt.serving.scoring import (
    category_codes,
    default_features,
    loggable,
    rules_decision,
    score_event,
)

log = logging.getLogger("fraudrt.serving")
score_log=logging.getLogger("fraudrt.scores")

@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    app.state.model = load_model(
        cfg["mlflow"]["tracking_uri"], cfg["model"]["name"], cfg["model"]["alias"]
    )
    app.state.codes=category_codes(app.state.model)
    # Short timeouts and no retries, so a Redis problem costs one timeout at most.
    timeout = cfg["serving"]["redis_timeout_ms"] / 1000
    app.state.redis=redis.Redis(
        host=cfg["redis"]["host"],
        port=cfg["redis"]["port"],
        decode_responses=True,
        socket_timeout=timeout,
        socket_connect_timeout=timeout,
        retry=Retry(NoBackoff(), 0),
    )
    app.state.thresholds=cfg["serving"]["thresholds"]
    app.state.rules = cfg["serving"]["rules"]
    app.state.fallbacks = Counter()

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
    fallbacks = []

    try:
        features=compute_features(state.redis,event)
    except redis.RedisError as error:
        log.warning("feature read failed, using defaults: %r", error)
        features = default_features()
        fallbacks.append("features")

    try:
        result=score_event(
            state.model,state.codes,event,features,state.thresholds,
            fallback_used=bool(fallbacks),
        )
    except Exception as error:  # noqa: BLE001 - any model failure must still get a decision
        log.warning("model failed, using rules: %r", error)
        result = rules_decision(event, state.rules, state.model.version)
        fallbacks.append("model")

    state.fallbacks.update(fallbacks)
    score_log.info(
        json.dumps(
            {
                "request":body.model_dump(mode="json"),
                "features":loggable(features),
                "fallbacks": fallbacks,
                **result,
            }
        )
    )
    return result
"""The scoring API. The model is loaded once, when the process starts."""
import json
import logging
import time
from contextlib import asynccontextmanager

import redis
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.backoff import NoBackoff
from redis.retry import Retry

from fraudrt.data.splits import REPO_ROOT, load_config
from fraudrt.features.online import compute_features
from fraudrt.serving.metrics import DECISIONS, FALLBACKS, LATENCY, SCORE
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
    """The process is alive. Checks nothing else, on purpose."""
    return {"status": "ok"}


@app.get("/readyz")
def readyz(request: Request):
    """The model is loaded and Redis answers."""
    state = request.app.state
    checks = {"model": getattr(state, "model", None) is not None}
    try:
        checks["redis"] = bool(state.redis.ping())
    except redis.RedisError:
        checks["redis"] = False
    ready = all(checks.values())
    body = {"status": "ready" if ready else "not ready", "checks": checks}
    return JSONResponse(body, status_code=200 if ready else 503)


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/score",response_model=ScoreResponse)
def score(body:ScoreRequest,request:Request):
    start = time.perf_counter()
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

    for kind in fallbacks:
        FALLBACKS.labels(kind).inc()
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
    DECISIONS.labels(result["decision"]).inc()
    if result["score"] is not None:
        SCORE.observe(result["score"])
    LATENCY.observe(time.perf_counter() - start)
    return result
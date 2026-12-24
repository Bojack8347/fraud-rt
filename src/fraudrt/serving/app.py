"""The scoring API. The model is loaded once, when the process starts."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from fraudrt.data.splits import load_config
from fraudrt.serving.model import load_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    app.state.model = load_model(
        cfg["mlflow"]["tracking_uri"], cfg["model"]["name"], cfg["model"]["alias"]
    )
    yield


app = FastAPI(title="fraud-rt", lifespan=lifespan)


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": app.state.model.version}
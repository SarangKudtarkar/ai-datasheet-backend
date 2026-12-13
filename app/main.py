import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from .predictor import UNITS, Predictor
from .schemas import RANGES, PredictRequest, SweepRequest


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor()  # load once, not on every request
    yield


app = FastAPI(title="AI Datasheet API", version="1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:4200").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "models": len(request.app.state.predictor.models)}


@app.get("/v1/metadata")
def metadata():
    return {"ranges": RANGES, "units": UNITS}


# Plain `def` on purpose: model inference is CPU-bound, so FastAPI runs it in a thread pool.
@app.post("/v1/predict")
def predict(body: PredictRequest, request: Request):
    inputs = body.model_dump()
    return {"inputs": inputs, "outputs": request.app.state.predictor.predict([inputs])[0]}


@app.post("/v1/sweep")
def sweep(body: SweepRequest, request: Request):
    rows = body.rows()
    outputs = request.app.state.predictor.predict(rows)
    return {"variable": body.variable,
            "points": [{"inputs": r, "outputs": o} for r, o in zip(rows, outputs)]}


@app.post("/predict", deprecated=True)
def legacy_predict(body: PredictRequest, request: Request):
    """Same response shape as the old Flask route, so the current Angular app keeps working."""
    result = request.app.state.predictor.predict([body.model_dump()])
    return {"prediction": json.dumps(result)}

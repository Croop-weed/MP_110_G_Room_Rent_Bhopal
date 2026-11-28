"""FastAPI application for the PG room rent prediction service."""

from __future__ import annotations

import logging
import math
import os
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from app.logging_config import RequestIdMiddleware, configure_logging
from app.model_loader import ChampionModelLoader, ModelLoadingError
from app.schemas import PredictionRequest, PredictionResponse


MODEL_URI = os.getenv("MLFLOW_MODEL_URI", "models:/pg-rent-g187@champion")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

LOGGER = logging.getLogger("pg_rent.application")


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Configure logging, load the champion model once, and log shutdown."""
    # Configured here rather than at import time so importing the module
    # (e.g. from tests) does not replace existing logging handlers.
    configure_logging()
    LOGGER.info("Application startup")
    try:
        application.state.model_loader.load()
    except ModelLoadingError:
        LOGGER.exception("Application startup model loading failed")
    yield
    LOGGER.info("Application shutdown")


app = FastAPI(title="PG Room Rent API", version="1.0", lifespan=lifespan)
app.add_middleware(RequestIdMiddleware)
app.state.model_loader = ChampionModelLoader(MODEL_URI, TRACKING_URI)


@app.get("/health")
def health(http_request: Request) -> dict[str, str | bool]:
    """Liveness and readiness endpoint.

    ``status`` stays "ok" while the process is alive (Kubernetes probes both use
    this path, so failing it would restart the pod). ``model_loaded`` shows
    whether the champion model is ready to serve predictions.
    """
    loader = http_request.app.state.model_loader
    return {"status": "ok", "model_loaded": bool(loader.is_loaded)}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest, http_request: Request) -> PredictionResponse:
    """Predict monthly rent using the complete registered preprocessing pipeline."""
    request_id = getattr(http_request.state, "request_id", None)
    started = time.perf_counter()
    try:
        loader = http_request.app.state.model_loader
        model = loader.load()
        features = request.model_dump()
        prediction = model.predict(pd.DataFrame([features]))
        value = float(prediction[0])
        if not math.isfinite(value):
            raise ValueError("Model returned a non-finite prediction")
        # Exactly one JSON line per prediction. The features are room details
        # only; no personal data is ever part of the request.
        LOGGER.info(
            "prediction",
            extra={
                "request_id": request_id,
                "features": features,
                "prediction": value,
                "model_version": loader.version,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            },
        )
        return PredictionResponse(prediction=value, model_version=loader.version)
    except ModelLoadingError as exc:
        LOGGER.exception("Model loading failure")
        raise HTTPException(
            status_code=503, detail="Champion model unavailable"
        ) from exc
    except Exception as exc:
        LOGGER.exception("Prediction failure")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

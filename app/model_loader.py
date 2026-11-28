"""Robust MLflow champion model loading."""

from __future__ import annotations

import joblib
import logging
from pathlib import Path
from typing import Any, Protocol

import mlflow


LOGGER = logging.getLogger("pg_rent.application")


class PredictionModel(Protocol):
    def predict(self, frame: Any) -> Any: ...


class ModelLoadingError(RuntimeError):
    """Raised when the registered champion cannot be loaded."""


class ChampionModelLoader:
    """Load the registered champion once and reuse it across requests."""

    def __init__(self, model_uri: str, tracking_uri: str) -> None:
        self.model_uri = model_uri
        self.tracking_uri = tracking_uri
        self._model: PredictionModel | None = None
        self.version: str | None = None

    @property
    def is_loaded(self) -> bool:
        """True once the champion model has been loaded successfully."""
        return self._model is not None

    def load(self) -> PredictionModel:
        if self._model is not None:
            return self._model
        LOGGER.info("Loading champion model", extra={"model_uri": self.model_uri})
        try:
            mlflow.set_tracking_uri(self.tracking_uri)
            self._model = mlflow.pyfunc.load_model(self.model_uri)
            self.version = self._resolve_version()
        except Exception:
            LOGGER.exception(
                "Champion URI load failed; resolving the same alias to packaged artifacts"
            )
            try:
                from mlflow import MlflowClient

                name = self.model_uri.split("/")[1].split("@")[0]
                alias = self.model_uri.rsplit("@", 1)[1]
                version = MlflowClient().get_model_version_by_alias(name, alias)
                model_id = version.source.rsplit("/", 1)[-1]
                roots = [Path("/app/mlruns"), Path.cwd() / "mlruns"]
                artifacts = [
                    artifact
                    for root in roots
                    for artifact in root.glob(f"*/models/{model_id}/artifacts")
                ]
                if not artifacts:
                    raise FileNotFoundError(
                        f"No packaged artifacts found for champion model {model_id}"
                    )
                try:
                    self._model = mlflow.pyfunc.load_model(str(artifacts[0]))
                except Exception:
                    self._model = joblib.load(artifacts[0] / "model.pkl")
                self.version = str(version.version)
                LOGGER.info(
                    "Packaged champion artifact loaded",
                    extra={"model_id": model_id, "version": version.version},
                )
                return self._model
            except Exception as exc:
                LOGGER.exception("Champion model loading failed")
                raise ModelLoadingError(
                    f"Could not load champion model {self.model_uri}"
                ) from exc
        LOGGER.info(
            "Champion model loaded",
            extra={"model_uri": self.model_uri, "version": self.version},
        )
        return self._model

    def _resolve_version(self) -> str | None:
        """Registry version behind an ``models:/<name>@<alias>`` URI, if any."""
        if "@" not in self.model_uri:
            return None
        try:
            from mlflow import MlflowClient

            name, alias = self.model_uri.removeprefix("models:/").split("@", 1)
            return str(MlflowClient().get_model_version_by_alias(name, alias).version)
        except Exception:
            LOGGER.warning("Could not resolve champion version", exc_info=True)
            return None

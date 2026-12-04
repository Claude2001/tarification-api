"""API de tarification : 4 routes conformes au contrat du TD.

Lancement : uv run uvicorn tarification.api:app --reload
Documentation : http://127.0.0.1:8000/docs (Swagger) et /openapi.json
"""

import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from tarification import __version__
from tarification.predict import Models, load_models, predict_amount, predict_frequency, predict_premium
from tarification.schemas import (
    AmountResponse,
    Contract,
    FrequencyResponse,
    HealthResponse,
    PremiumResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Les modèles sont chargés une seule fois au démarrage, et non à chaque requête
    app.state.models = load_models()
    yield


app = FastAPI(
    title="API de tarification automobile",
    description=(
        "Prédit la prime pure d'un contrat d'assurance auto.\n\n"
        "**Prime pure = probabilité de sinistre (régression logistique) × montant moyen "
        "d'un sinistre (GLM Gamma).**"
    ),
    version=__version__,
    lifespan=lifespan,
)


def _json_safe(value: Any) -> Any:
    """Remplace NaN et ±Infinity (refusés par le format JSON) par du texte."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    return value


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Renvoie une erreur 422 lisible pour toute entrée invalide.

    Sans ce gestionnaire, une entrée contenant NaN ou Infinity provoquait une erreur 500 :
    FastAPI recopie l'entrée fautive dans le message d'erreur, et NaN ne peut pas être écrit en JSON.
    """
    return JSONResponse(status_code=422, content={"detail": _json_safe(jsonable_encoder(exc.errors()))})


def _models(request: Request) -> Models:
    return request.app.state.models


def _features(contract: Contract) -> dict:
    return contract.model_dump()


@app.get("/health", response_model=HealthResponse, tags=["Santé"])
def health() -> HealthResponse:
    """Vérifie que l'application répond."""
    return HealthResponse(status="ok")


@app.post("/predict_frequency", response_model=FrequencyResponse, tags=["Prédiction"])
def route_predict_frequency(contract: Contract, request: Request) -> FrequencyResponse:
    """Probabilité que le contrat ait un sinistre."""
    return FrequencyResponse(frequency=predict_frequency(_features(contract), _models(request)))


@app.post("/predict_amount", response_model=AmountResponse, tags=["Prédiction"])
def route_predict_amount(contract: Contract, request: Request) -> AmountResponse:
    """Montant moyen d'un sinistre, s'il y en a un."""
    return AmountResponse(amount=predict_amount(_features(contract), _models(request)))


@app.post("/predict", response_model=PremiumResponse, tags=["Prédiction"])
def route_predict(contract: Contract, request: Request) -> PremiumResponse:
    """Prédiction agrégée : fréquence, montant et prime pure."""
    return PremiumResponse(**predict_premium(_features(contract), _models(request)))

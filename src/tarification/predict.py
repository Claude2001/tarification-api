"""Prédiction sur un contrat : probabilité de sinistre, montant moyen et prime pure."""

import pickle
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from sklearn.pipeline import Pipeline

from tarification.config import AMOUNT_MODEL_PATH, FREQUENCY_MODEL_PATH
from tarification.preprocessing import to_frame


@dataclass(frozen=True)
class Models:
    frequence: Pipeline
    gravite: Pipeline


def _load(path: Path) -> Pipeline:
    if not path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {path}. Lancez d'abord `uv run python -m tarification.train`."
        )
    with path.open("rb") as f:
        return pickle.load(f)  # noqa: S301 (fichier produit par notre propre script d'entraînement)


@lru_cache(maxsize=1)
def load_models() -> Models:
    """Charge les deux modèles une seule fois, puis les garde en mémoire."""
    return Models(frequence=_load(FREQUENCY_MODEL_PATH), gravite=_load(AMOUNT_MODEL_PATH))


def predict_frequency(contract: Mapping[str, Any], models: Models | None = None) -> float:
    """Probabilité que le contrat ait un sinistre (entre 0 et 1)."""
    models = models or load_models()
    proba = models.frequence.predict_proba(to_frame(contract))[0, 1]
    return float(proba)


def predict_amount(contract: Mapping[str, Any], models: Models | None = None) -> float:
    """Montant moyen attendu d'un sinistre, en euros (toujours positif grâce au lien log du GLM Gamma)."""
    models = models or load_models()
    montant = models.gravite.predict(to_frame(contract))[0]
    return float(montant)


def predict_premium(contract: Mapping[str, Any], models: Models | None = None) -> dict[str, float]:
    """Prime pure = probabilité de sinistre × montant moyen d'un sinistre."""
    frequency = predict_frequency(contract, models)
    amount = predict_amount(contract, models)
    return {"frequency": frequency, "amount": amount, "premium": frequency * amount}

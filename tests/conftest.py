import copy

import pytest
from fastapi.testclient import TestClient

from tarification.api import app
from tarification.predict import Models, load_models
from tarification.schemas import EXEMPLE_CONTRAT


@pytest.fixture
def contrat() -> dict:
    """Le contrat d'exemple de l'énoncé (copie neuve pour chaque test)."""
    return copy.deepcopy(EXEMPLE_CONTRAT)


@pytest.fixture(scope="session")
def models() -> Models:
    return load_models()


@pytest.fixture(scope="session")
def client():
    # Le bloc `with` déclenche le démarrage de l'API (chargement des modèles)
    with TestClient(app) as c:
        yield c

"""Tests de l'API : respect du contrat d'API du TD."""

import json

import pytest

ROUTES_PREDICTION = ["/predict_frequency", "/predict_amount", "/predict"]


# ---------- Routes et format des réponses ----------


def test_health(client):
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json() == {"status": "ok"}


@pytest.mark.parametrize(
    ("route", "cles"),
    [
        ("/predict_frequency", {"frequency"}),
        ("/predict_amount", {"amount"}),
        ("/predict", {"frequency", "amount", "premium"}),
    ],
)
def test_format_des_reponses(client, contrat, route, cles):
    reponse = client.post(route, json=contrat)
    assert reponse.status_code == 200
    corps = reponse.json()
    assert set(corps) == cles
    for valeur in corps.values():
        assert isinstance(valeur, float)  # un nombre JSON, pas une chaîne
        assert valeur >= 0


def test_prime_egale_frequence_fois_montant(client, contrat):
    r = client.post("/predict", json=contrat).json()
    assert r["premium"] == pytest.approx(r["frequency"] * r["amount"], rel=1e-12)


def test_routes_coherentes_entre_elles(client, contrat):
    agregee = client.post("/predict", json=contrat).json()
    assert agregee["frequency"] == client.post("/predict_frequency", json=contrat).json()["frequency"]
    assert agregee["amount"] == client.post("/predict_amount", json=contrat).json()["amount"]


@pytest.mark.parametrize("route", ROUTES_PREDICTION)
def test_meme_entree_meme_prediction(client, contrat, route):
    assert client.post(route, json=contrat).json() == client.post(route, json=contrat).json()


# ---------- Entrées valides particulières ----------


def test_champs_nullables_acceptes(client, contrat):
    contrat.update(sex_conducteur2=None, anciennete_vehicule=None)
    assert client.post("/predict", json=contrat).status_code == 200


def test_champs_nullables_absents_traites_comme_null(client, contrat):
    """Swagger retire les champs à null de son exemple : un champ nullable absent doit être accepté."""
    avec_null = client.post("/predict", json=dict(contrat, sex_conducteur2=None, anciennete_vehicule=None))
    sans_les_champs = {
        k: v for k, v in contrat.items() if k not in {"sex_conducteur2", "anciennete_vehicule"}
    }
    absent = client.post("/predict", json=sans_les_champs)
    assert absent.status_code == 200
    assert absent.json() == avec_null.json()


def test_exemple_de_swagger_accepte(client):
    """Reproduit le corps envoyé par le bouton « Try it out » de /docs : l'exemple, sans les champs à null."""
    exemple = client.get("/openapi.json").json()["components"]["schemas"]["Contract"]["examples"][0]
    corps = {k: v for k, v in exemple.items() if v is not None}
    assert client.post("/predict", json=corps).status_code == 200


def test_identifiants_facultatifs(client, contrat):
    for champ in ["id_client", "id_vehicule", "id_contrat"]:
        del contrat[champ]
    assert client.post("/predict", json=contrat).status_code == 200


def test_champ_en_plus_ignore(client, contrat):
    contrat["index"] = 50000
    assert client.post("/predict", json=contrat).status_code == 200


def test_entier_accepte_pour_un_champ_decimal(client, contrat):
    contrat["bonus"] = 1
    assert client.post("/predict", json=contrat).status_code == 200


# ---------- Entrées invalides : toujours 4xx, jamais 500 ----------


def _sans(contrat: dict, champ: str) -> dict:
    return {k: v for k, v in contrat.items() if k != champ}


CAS_INVALIDES = {
    "champ manquant": lambda c: _sans(c, "bonus"),
    "autre champ manquant": lambda c: _sans(c, "code_postal"),
    "texte au lieu d'un nombre": lambda c: dict(c, bonus="abc"),
    "nombre écrit en texte": lambda c: dict(c, age_conducteur1="85"),
    "décimal au lieu d'un entier": lambda c: dict(c, duree_contrat=2.5),
    "nombre au lieu d'un texte": lambda c: dict(c, code_postal=36233),
    "catégorie inconnue": lambda c: dict(c, type_contrat="Premium"),
    "valeur négative": lambda c: dict(c, age_conducteur1=-5),
    "null interdit": lambda c: dict(c, bonus=None),
    "booléen": lambda c: dict(c, paiement=True),
}


@pytest.mark.parametrize("route", ROUTES_PREDICTION)
@pytest.mark.parametrize("cas", CAS_INVALIDES)
def test_entree_invalide_renvoie_422(client, contrat, route, cas):
    reponse = client.post(route, json=CAS_INVALIDES[cas](contrat))
    assert reponse.status_code == 422


@pytest.mark.parametrize("route", ROUTES_PREDICTION)
@pytest.mark.parametrize(
    ("contenu", "type_contenu"),
    [
        ("", "application/json"),  # corps vide
        ("{}", "application/json"),  # objet vide
        ("[]", "application/json"),  # liste au lieu d'un objet
        ("{pas du json", "application/json"),  # JSON mal formé
        ("NaN", "application/json"),
    ],
)
def test_corps_invalide_renvoie_422(client, route, contenu, type_contenu):
    reponse = client.post(route, content=contenu, headers={"Content-Type": type_contenu})
    assert 400 <= reponse.status_code < 500


@pytest.mark.parametrize("valeur", [float("inf"), float("-inf"), float("nan")])
def test_valeur_non_finie_refusee(client, contrat, valeur):
    """Python accepte Infinity et NaN dans un JSON : l'API doit les refuser avec une 422, pas une 500."""
    contenu = json.dumps(dict(contrat, bonus=valeur))  # écrit "Infinity" ou "NaN"
    reponse = client.post("/predict", content=contenu, headers={"Content-Type": "application/json"})
    assert reponse.status_code == 422


def test_mauvaise_methode_http(client):
    assert client.get("/predict").status_code == 405


# ---------- Documentation ----------


def test_documentation_openapi(client):
    reponse = client.get("/openapi.json")
    assert reponse.status_code == 200
    chemins = reponse.json()["paths"]
    assert {"/health", "/predict_frequency", "/predict_amount", "/predict"} <= set(chemins)


def test_page_swagger(client):
    reponse = client.get("/docs")
    assert reponse.status_code == 200
    assert "swagger" in reponse.text.lower()

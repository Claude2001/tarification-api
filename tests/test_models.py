"""Tests des modèles sauvegardés : chargement, valeurs plausibles, stabilité."""

import json

import pytest
import sklearn

from tarification.config import METADATA_PATH
from tarification.predict import predict_amount, predict_frequency, predict_premium


def test_modeles_entraines_avec_la_version_installee_de_scikit_learn():
    """Un pickle n'est fiable qu'avec la version de scikit-learn qui l'a créé."""
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    assert metadata["scikit_learn"] == sklearn.__version__


def test_frequence_est_une_probabilite(models, contrat):
    assert 0 <= predict_frequency(contrat, models) <= 1


def test_montant_est_positif(models, contrat):
    assert predict_amount(contrat, models) > 0


def test_valeurs_renvoyees_sont_des_float_python(models, contrat):
    """Les nombres numpy ne sont pas toujours acceptés en JSON."""
    resultat = predict_premium(contrat, models)
    assert all(type(v) is float for v in resultat.values())


def test_prime_egale_frequence_fois_montant(models, contrat):
    r = predict_premium(contrat, models)
    assert r["premium"] == r["frequency"] * r["amount"]


def test_meme_entree_meme_prediction(models, contrat):
    assert predict_premium(contrat, models) == predict_premium(dict(contrat), models)


def test_prime_dans_un_ordre_de_grandeur_plausible(models, contrat):
    """La prime pure moyenne observée est d'environ 103 € ; un contrat isolé reste loin des extrêmes."""
    assert 0 < predict_premium(contrat, models)["premium"] < 2000


@pytest.mark.parametrize(
    "modification",
    [
        {"marque_vehicule": "MARQUE_INCONNUE", "modele_vehicule": "MODELE_INCONNU"},
        {"code_postal": "2A004"},
        {"poids_vehicule": 0, "prix_vehicule": 0},
        {"anciennete_vehicule": None, "sex_conducteur2": None},
        {"conducteur2": "Yes", "age_conducteur2": 20, "sex_conducteur2": "F", "anciennete_permis2": 2},
    ],
)
def test_cas_particuliers_donnent_une_prediction_valide(models, contrat, modification):
    contrat.update(modification)
    r = predict_premium(contrat, models)
    assert 0 <= r["frequency"] <= 1
    assert r["amount"] > 0


def test_un_contrat_mini_est_moins_risque_qu_un_contrat_maxi(models, contrat):
    """Validation du sens : l'analyse montrait 1,7 % de sinistres en Mini contre 7,5 % en Maxi."""
    maxi = predict_frequency(dict(contrat, type_contrat="Maxi"), models)
    mini = predict_frequency(dict(contrat, type_contrat="Mini"), models)
    assert mini < maxi


def test_le_sexe_n_a_aucun_effet_sur_la_prime(models, contrat):
    """Le sexe est interdit en tarification (arrêt Test-Achats) : il n'est pas utilisé par les modèles."""
    homme = predict_premium(dict(contrat, sex_conducteur1="M"), models)
    femme = predict_premium(dict(contrat, sex_conducteur1="F"), models)
    assert homme == femme

"""Test de l'entraînement sur un petit jeu synthétique (les vraies données ne sont pas dans le dépôt)."""

import numpy as np
import pandas as pd

from tarification.predict import Models, predict_premium
from tarification.preprocessing import to_frame
from tarification.train import train_models


def _jeu_synthetique(contrat: dict, n: int = 400) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(0)
    lignes = []
    for _ in range(n):
        lignes.append(
            dict(
                contrat,
                bonus=float(rng.choice([0.5, 0.7, 1.0])),
                type_contrat=str(rng.choice(["Maxi", "Median1", "Median2", "Mini"])),
                age_conducteur1=int(rng.integers(20, 90)),
                anciennete_vehicule=float(rng.integers(0, 20)),
                modele_vehicule=str(rng.choice(["306", "CLIO", "GOLF"])),
                code_postal=str(rng.choice(["36233", "06088", "75056"])),
            )
        )
    X = to_frame(lignes)
    sinistre = pd.Series(rng.random(n) < 0.2).astype(int)
    montant = pd.Series(np.where(sinistre == 1, rng.gamma(2.0, 900.0, n), 0.0))
    return X, sinistre, montant


def test_entrainement_puis_prediction(contrat):
    X, sinistre, montant = _jeu_synthetique(contrat)
    frequence, gravite = train_models(X, sinistre, montant)
    r = predict_premium(contrat, Models(frequence=frequence, gravite=gravite))
    assert 0 <= r["frequency"] <= 1
    assert r["amount"] > 0


def test_entrainement_reproductible(contrat):
    """Mêmes données → mêmes modèles → mêmes prédictions (graine fixée)."""
    X, sinistre, montant = _jeu_synthetique(contrat)
    a = Models(*train_models(X, sinistre, montant))
    b = Models(*train_models(X, sinistre, montant))
    assert predict_premium(contrat, a) == predict_premium(contrat, b)

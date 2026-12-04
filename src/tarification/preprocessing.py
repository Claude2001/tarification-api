"""Traitement des données, utilisable sur un tableau entier (entraînement) ou sur un seul contrat (API).

Le traitement est découpé en deux parties :
- `Preparation` : nettoyage métier (valeurs impossibles, département). Les médianes sont apprises
  pendant `fit` sur les données d'entraînement, puis simplement appliquées pendant `transform`.
  C'est ce qui permet de traiter un contrat seul : rien n'est recalculé sur la ligne reçue.
- `build_preprocessor` : mise à l'échelle et encodage des variables catégorielles.
"""

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from tarification.config import CAT_GRANDES, CAT_PETITES, FEATURES, NUM_VARS, NUMERIC_FEATURES, SEED


class Preparation(BaseEstimator, TransformerMixin):
    """Nettoyage métier, identique à la classe du notebook (section 3.3).

    - poids ou prix à 0 : remplacés par la médiane du même modèle de voiture (médiane globale sinon) ;
    - âge du véhicule manquant : médiane ;
    - permis obtenu avant 16 ans : ancienneté limitée à âge − 18 ;
    - code postal : remplacé par le département (2 premiers caractères).
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Preparation":
        self.med_modele_: dict[str, pd.Series] = {}
        self.med_: dict[str, float] = {}
        for col in ["poids_vehicule", "prix_vehicule"]:
            valeurs = X[col].replace(0, np.nan)
            self.med_modele_[col] = valeurs.groupby(X["modele_vehicule"]).median().dropna()
            self.med_[col] = float(valeurs.median())
        self.med_anc_ = float(X["anciennete_vehicule"].median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in ["poids_vehicule", "prix_vehicule"]:
            par_modele = X["modele_vehicule"].map(self.med_modele_[col])
            X[col] = X[col].astype(float).replace(0, np.nan).fillna(par_modele).fillna(self.med_[col])
        X["anciennete_vehicule"] = X["anciennete_vehicule"].astype(float).fillna(self.med_anc_)
        plafond = (X["age_conducteur1"] - 18).clip(lower=0)
        X["anciennete_permis1"] = X["anciennete_permis1"].clip(upper=plafond)
        # astype(str) : le code postal doit rester du texte (« 06088 », codes corses « 2A004 »)
        X["departement"] = X["code_postal"].astype(str).str[:2]
        return X


def build_preprocessor(target: Literal["binary", "continuous"]) -> Pipeline:
    """Préparation pour les modèles linéaires (`prep_lineaire` dans le notebook).

    `TargetEncoder` apprend le taux moyen de chaque catégorie par validation croisée interne. Le découpage
    dépend de la cible : stratifié pour la fréquence (0/1), simple pour le montant. On le précise ici, car
    `random_state` dans `TargetEncoder` est déprécié depuis scikit-learn 1.9 (même résultat).
    """
    if target == "binary":
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    else:
        cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    encodage = ColumnTransformer(
        [
            ("num", StandardScaler(), NUM_VARS),
            (
                "onehot",
                OneHotEncoder(min_frequency=30, handle_unknown="infrequent_if_exist", sparse_output=False),
                CAT_PETITES,
            ),
            (
                "taux_moyen",
                make_pipeline(TargetEncoder(smooth=50, cv=cv), StandardScaler()),
                CAT_GRANDES,
            ),
        ]
    )
    return Pipeline([("nettoyage", Preparation()), ("encodage", encodage)])


def to_frame(contracts: Mapping[str, Any] | list[Mapping[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    """Transforme un contrat (dictionnaire JSON), une liste de contrats ou un tableau en entrée du modèle.

    Garantit les mêmes colonnes, dans le même ordre et avec les mêmes types à l'entraînement
    (tout le fichier) et dans l'API (un seul contrat).
    """
    if isinstance(contracts, pd.DataFrame):
        df = contracts
    elif isinstance(contracts, Mapping):
        df = pd.DataFrame([contracts])
    else:
        df = pd.DataFrame(list(contracts))
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Champs manquants : {missing}")
    df = df[FEATURES].copy()
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
    df["code_postal"] = df["code_postal"].astype(str)
    return df

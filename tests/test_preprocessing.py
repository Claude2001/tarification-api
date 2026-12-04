"""Tests du traitement des données, en particulier sur UN seul contrat."""

import numpy as np
import pandas as pd
import pytest

from tarification.config import FEATURES
from tarification.preprocessing import Preparation, to_frame


@pytest.fixture
def mini_train(contrat: dict) -> pd.DataFrame:
    """Petit jeu d'entraînement : 3 Peugeot 306 et 1 Clio, avec des poids connus."""
    lignes = []
    for modele, poids, prix in [("306", 1200, 20000), ("306", 1220, 21000), ("306", 1300, 22000),
                                ("CLIO", 900, 12000)]:  # fmt: skip
        ligne = dict(contrat, modele_vehicule=modele, poids_vehicule=poids, prix_vehicule=prix)
        lignes.append(ligne)
    return to_frame(lignes)


# ---------- to_frame : du JSON au tableau ----------


def test_un_contrat_donne_une_ligne_avec_les_colonnes_du_modele(contrat):
    df = to_frame(contrat)
    assert df.shape == (1, len(FEATURES))
    assert list(df.columns) == FEATURES


def test_les_identifiants_ne_sont_pas_donnes_au_modele(contrat):
    df = to_frame(contrat)
    assert not {"id_client", "id_vehicule", "id_contrat"} & set(df.columns)


def test_champ_manquant_leve_une_erreur(contrat):
    del contrat["bonus"]
    with pytest.raises(ValueError, match="bonus"):
        to_frame(contrat)


def test_valeur_nulle_devient_nan(contrat):
    contrat["anciennete_vehicule"] = None
    assert np.isnan(to_frame(contrat).loc[0, "anciennete_vehicule"])


def test_code_postal_reste_du_texte(contrat):
    contrat["code_postal"] = "06088"
    assert to_frame(contrat).loc[0, "code_postal"] == "06088"


# ---------- Preparation : nettoyage métier ----------


@pytest.mark.parametrize(("code_postal", "departement"), [("36233", "36"), ("06088", "06"), ("2A004", "2A")])
def test_departement(mini_train, contrat, code_postal, departement):
    prep = Preparation().fit(mini_train)
    contrat["code_postal"] = code_postal
    assert prep.transform(to_frame(contrat)).loc[0, "departement"] == departement


def test_poids_nul_remplace_par_la_mediane_du_meme_modele(mini_train, contrat):
    prep = Preparation().fit(mini_train)
    contrat.update(modele_vehicule="306", poids_vehicule=0)
    assert prep.transform(to_frame(contrat)).loc[0, "poids_vehicule"] == 1220  # médiane des 306


def test_poids_nul_et_modele_inconnu_remplace_par_la_mediane_globale(mini_train, contrat):
    prep = Preparation().fit(mini_train)
    contrat.update(modele_vehicule="MODELE_INCONNU", poids_vehicule=0)
    assert prep.transform(to_frame(contrat)).loc[0, "poids_vehicule"] == 1210  # médiane des 4 véhicules


def test_age_du_vehicule_manquant_remplace_par_la_mediane(mini_train, contrat):
    prep = Preparation().fit(mini_train)
    contrat["anciennete_vehicule"] = None
    assert prep.transform(to_frame(contrat)).loc[0, "anciennete_vehicule"] == 10


def test_permis_avant_16_ans_est_plafonne(mini_train, contrat):
    prep = Preparation().fit(mini_train)
    contrat.update(age_conducteur1=30, anciennete_permis1=25)
    assert prep.transform(to_frame(contrat)).loc[0, "anciennete_permis1"] == 12  # 30 − 18


def test_le_traitement_ne_modifie_pas_l_entree(mini_train, contrat):
    prep = Preparation().fit(mini_train)
    df = to_frame(dict(contrat, poids_vehicule=0))
    prep.transform(df)
    assert df.loc[0, "poids_vehicule"] == 0


# ---------- Préparation complète (celle des modèles sauvegardés) ----------


def test_preparation_complete_sans_valeur_manquante(models, contrat):
    contrat.update(anciennete_vehicule=None, poids_vehicule=0, marque_vehicule="INCONNUE",
                   modele_vehicule="INCONNU", code_postal="99999")  # fmt: skip
    X = models.frequence.named_steps["prep"].transform(to_frame(contrat))
    assert X.shape[0] == 1
    assert not np.isnan(X).any()


def test_un_contrat_seul_est_traite_comme_dans_un_tableau(models, contrat):
    """Le traitement d'une ligne ne doit pas dépendre des autres lignes reçues."""
    autre = dict(contrat, bonus=1.2, type_contrat="Mini", modele_vehicule="CLIO", marque_vehicule="RENAULT")
    prep = models.frequence.named_steps["prep"]
    seul = prep.transform(to_frame(contrat))
    dans_un_tableau = prep.transform(to_frame([contrat, autre]))
    np.testing.assert_allclose(seul[0], dans_un_tableau[0])

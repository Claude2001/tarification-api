"""Constantes du projet : chemins, variables utilisées et réglages retenus dans le notebook."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
# Dossier des modèles : modifiable par variable d'environnement (utilisé dans l'image Docker)
MODELS_DIR = Path(os.environ.get("TARIFICATION_MODELS_DIR", ROOT / "models"))

FREQUENCY_MODEL_PATH = MODELS_DIR / "frequence.pkl"
AMOUNT_MODEL_PATH = MODELS_DIR / "gravite.pkl"
METADATA_PATH = MODELS_DIR / "metadata.json"

SEED = 42

# Colonnes données au modèle, dans cet ordre (celles du test Kaggle, sans "index").
# Les identifiants et le sexe sont acceptés par l'API mais ne sont jamais utilisés pour tarifer.
FEATURES = [
    "bonus", "type_contrat", "duree_contrat", "anciennete_info", "freq_paiement", "paiement",
    "utilisation", "code_postal", "conducteur2", "age_conducteur1", "age_conducteur2",
    "sex_conducteur1", "sex_conducteur2", "anciennete_permis1", "anciennete_permis2",
    "anciennete_vehicule", "cylindre_vehicule", "din_vehicule", "essence_vehicule",
    "marque_vehicule", "modele_vehicule", "debut_vente_vehicule", "fin_vente_vehicule",
    "vitesse_vehicule", "type_vehicule", "prix_vehicule", "poids_vehicule",
]  # fmt: skip

# Variables réellement utilisées par les pipelines (section 3.3 du notebook)
NUM_VARS = [
    "bonus", "duree_contrat", "anciennete_info", "age_conducteur1", "anciennete_permis1",
    "age_conducteur2", "anciennete_vehicule", "cylindre_vehicule", "din_vehicule",
    "vitesse_vehicule", "prix_vehicule", "poids_vehicule",
]  # fmt: skip
CAT_PETITES = ["type_contrat", "freq_paiement", "paiement", "utilisation", "conducteur2",
               "essence_vehicule", "type_vehicule"]  # fmt: skip
CAT_GRANDES = ["departement", "marque_vehicule", "modele_vehicule"]

NUMERIC_FEATURES = [c for c in FEATURES if c in NUM_VARS or c in {
    "anciennete_permis2", "debut_vente_vehicule", "fin_vente_vehicule"}]  # fmt: skip

# Réglages choisis par validation croisée dans le notebook (sections 5 et 6)
FREQUENCY_C = 0.01  # régression logistique
AMOUNT_ALPHA = 1.0  # GLM Gamma

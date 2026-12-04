"""Entraîne les deux modèles retenus dans le notebook et les sauvegarde au format pickle.

Usage : uv run python -m tarification.train [--data data/train.csv]

Important : les modèles doivent être sauvegardés depuis ce script, et non depuis le notebook.
Un objet pickle garde le chemin de ses classes. Sauvegardé depuis un notebook, `Preparation`
serait enregistrée comme `__main__.Preparation` et ne pourrait pas être rechargée par l'API.
"""

import argparse
import json
import pickle
import platform
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.linear_model import GammaRegressor, LogisticRegression
from sklearn.pipeline import Pipeline

from tarification.config import (
    AMOUNT_ALPHA,
    AMOUNT_MODEL_PATH,
    DATA_DIR,
    FREQUENCY_C,
    FREQUENCY_MODEL_PATH,
    METADATA_PATH,
    MODELS_DIR,
)
from tarification.preprocessing import build_preprocessor, to_frame


def build_frequency_model() -> Pipeline:
    """Probabilité d'avoir un sinistre : régression logistique (section 5 du notebook)."""
    return Pipeline(
        [("prep", build_preprocessor("binary")), ("modele", LogisticRegression(C=FREQUENCY_C, max_iter=3000))]
    )


def build_amount_model() -> Pipeline:
    """Montant moyen d'un sinistre : GLM Gamma avec lien log (section 6 du notebook)."""
    return Pipeline(
        [
            ("prep", build_preprocessor("continuous")),
            ("modele", GammaRegressor(alpha=AMOUNT_ALPHA, max_iter=3000)),
        ]
    )


def load_train(path: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Charge le fichier d'entraînement et renvoie (variables, cible fréquence, cible montant)."""
    train = pd.read_csv(path, dtype={"code_postal": str})
    X = to_frame(train)
    sinistre = (train["montant_sinistre"] > 0).astype(int)
    return X, sinistre, train["montant_sinistre"]


def train_models(X: pd.DataFrame, sinistre: pd.Series, montant: pd.Series) -> tuple[Pipeline, Pipeline]:
    """Entraîne la fréquence sur tous les contrats, et la gravité sur les seuls contrats sinistrés."""
    frequence = build_frequency_model().fit(X, sinistre)
    avec_sinistre = sinistre == 1
    gravite = build_amount_model().fit(X[avec_sinistre], montant[avec_sinistre])
    return frequence, gravite


def save_models(frequence: Pipeline, gravite: Pipeline, n_contrats: int, n_sinistres: int) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with FREQUENCY_MODEL_PATH.open("wb") as f:
        pickle.dump(frequence, f)
    with AMOUNT_MODEL_PATH.open("wb") as f:
        pickle.dump(gravite, f)
    metadata = {
        "entraine_le": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "frequence": {"modele": "LogisticRegression", "C": FREQUENCY_C, "n_contrats": n_contrats},
        "gravite": {"modele": "GammaRegressor", "alpha": AMOUNT_ALPHA, "n_sinistres": n_sinistres},
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA_DIR / "train.csv", help="chemin de train.csv")
    args = parser.parse_args()

    X, sinistre, montant = load_train(args.data)
    frequence, gravite = train_models(X, sinistre, montant)
    save_models(frequence, gravite, n_contrats=len(X), n_sinistres=int(sinistre.sum()))
    print(f"Modèles sauvegardés dans {MODELS_DIR} ({len(X)} contrats, {int(sinistre.sum())} sinistres).")


if __name__ == "__main__":
    main()

# API de tarification automobile

Mise en production des modèles du projet de Data Science (M2 Fintech, CY Tech) : une API qui calcule la
**prime pure** d'un contrat d'assurance auto.

$$\text{prime} = \underbrace{P(\text{sinistre})}_{\text{régression logistique}} \times \underbrace{E[\text{montant} \mid \text{sinistre}]}_{\text{GLM Gamma}}$$

Les deux modèles et leurs réglages viennent du notebook `notebooks/projet_tarification.ipynb` :
régression logistique (`C = 0,01`) pour la fréquence, GLM Gamma avec lien log (`alpha = 1`) pour la gravité.
Les prédictions du script sont identiques à celles du notebook (écart maximal de l'ordre de 10⁻¹² €).

## Structure du dépôt

```
├── src/tarification/
│   ├── config.py           chemins, variables utilisées, réglages retenus
│   ├── preprocessing.py    nettoyage (classe Preparation) et encodage, pour 1 contrat ou un tableau
│   ├── train.py            entraîne et sauvegarde les deux modèles (pickle)
│   ├── predict.py          prédiction sur un contrat : fréquence, montant, prime
│   ├── schemas.py          contrat d'API : validation des entrées et format des sorties (Pydantic)
│   └── api.py              les 4 routes FastAPI
├── models/                 frequence.pkl, gravite.pkl, metadata.json (versions utilisées)
├── tests/                  tests du traitement, des modèles, de l'entraînement et de l'API
├── notebooks/              notebook de développement (Data Science)
├── data/                   train.csv, test.csv (non versionnés, à ajouter en local)
├── Dockerfile
└── .github/workflows/ci.yml
```

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/) (gestion de Python et des dépendances), Git, et Docker pour l'image.

```bash
uv sync                      # crée .venv et installe les versions exactes du fichier uv.lock
uv run pre-commit install    # vérifie la qualité du code avant chaque commit
```

## Réentraîner les modèles

Placer `train.csv` dans `data/`, puis :

```bash
uv run python -m tarification.train
```

Les modèles sont sauvegardés dans `models/`. **Ils doivent être créés par ce script, et non depuis un
notebook** : un pickle enregistre le chemin de ses classes, et une classe définie dans un notebook
(`__main__.Preparation`) ne pourrait pas être rechargée par l'API.

`scikit-learn` est figé à une version précise (`pyproject.toml`) : un modèle sauvegardé doit être rechargé
avec la même version. La version utilisée est notée dans `models/metadata.json`, et un test le vérifie.

## Lancer l'API

```bash
uv run uvicorn tarification.api:app --reload
```

- Documentation interactive (Swagger) : http://127.0.0.1:8000/docs
- Spécification OpenAPI : http://127.0.0.1:8000/openapi.json

| Route | Méthode | Réponse |
|---|---|---|
| `/health` | GET | `{"status": "ok"}` |
| `/predict_frequency` | POST | `{"frequency": 0.0607}` |
| `/predict_amount` | POST | `{"amount": 1570.11}` |
| `/predict` | POST | `{"frequency": 0.0607, "amount": 1570.11, "premium": 95.26}` |

Exemple avec le contrat de l'énoncé :

```bash
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d @tests/exemple_contrat.json
```

### Règles du contrat d'API

- une entrée = un seul contrat en JSON, avec les colonnes du jeu de données (hors cibles) ;
- `sex_conducteur2` et `anciennete_vehicule` peuvent valoir `null`, et un de ces deux champs absent est traité
  comme `null` (Swagger retire les champs à `null` de l'exemple qu'il envoie) ; tous les autres champs du
  contrat sont obligatoires ;
- les identifiants (`id_client`, `id_vehicule`, `id_contrat`) sont facultatifs : ils ne servent pas
  à tarifer et n'existent pas dans le fichier test Kaggle ;
- les champs en plus (par exemple `index`) sont ignorés ;
- le sexe est accepté mais **jamais utilisé** (tarification interdite selon le sexe dans l'UE) ;
- `premium = frequency × amount`, et une même entrée donne toujours la même réponse ;
- toute entrée invalide renvoie une erreur **422**, jamais 500 : champ manquant, mauvais type
  (validation stricte : `"85"` n'est pas un entier), catégorie inconnue, valeur négative, `null` non
  autorisé, corps vide ou JSON mal formé, `NaN` ou `Infinity`.

## Tests

```bash
uv run pytest --cov --cov-report=term-missing
```

| Fichier | Ce qui est testé |
|---|---|
| `test_preprocessing.py` | un contrat → une ligne, champs manquants, `null`, code postal en texte (`06088`, `2A004`), imputation du poids (même modèle, puis médiane globale), plafonnement du permis, aucun `NaN` après préparation, un contrat seul traité comme dans un tableau |
| `test_models.py` | version de scikit-learn, probabilité dans [0, 1], montant > 0, sorties en `float` Python, prime = fréquence × montant, stabilité, cas particuliers (catégories inconnues, valeurs nulles), sens métier (Mini moins risqué que Maxi), le sexe ne change pas la prime |
| `test_train.py` | entraînement complet sur un petit jeu synthétique, reproductibilité |
| `test_api.py` | les 4 routes et leur format, cohérence entre routes, stabilité, entrées valides particulières, 10 contrats invalides et 5 corps de requête invalides sur chaque route, `NaN` et `Infinity` (toujours 422, jamais 500), documentation OpenAPI et Swagger |

## Qualité du code

```bash
uv run ruff check .          # erreurs et mauvaises pratiques
uv run ruff format .         # mise en forme automatique
```

## Docker

```bash
docker build -t tarification-api .
docker run -p 8000:8000 tarification-api
```

L'image contient uniquement le code, les modèles et les dépendances de production (sans les tests ni les
données). Elle tourne avec un utilisateur non administrateur et vérifie sa santé avec `/health`.

## Intégration continue (GitHub Actions)

À chaque push et pull request, `.github/workflows/ci.yml` :

1. installe les dépendances exactes avec uv ;
2. vérifie la qualité du code (`ruff check`, `ruff format --check`) ;
3. lance les tests avec la couverture ;
4. construit l'image Docker et la teste (`/health`, `/predict`) ;
5. sur `main` uniquement, publie l'image sur GitHub Container Registry (`ghcr.io/<compte>/<dépôt>`).

## Déploiement continu (CD)

### Veille : qu'est-ce que la CD ?

La **CI** vérifie automatiquement que le code fonctionne ; la **CD** met automatiquement en ligne une
version vérifiée. On distingue deux niveaux :

- **livraison continue** (*Continuous Delivery*) : chaque version validée est prête à être déployée
  (image construite et publiée), mais une personne déclenche la mise en production ;
- **déploiement continu** (*Continuous Deployment*) : la mise en production est elle-même automatique,
  sans intervention humaine, dès que la CI est verte.

Trois façons courantes de déclencher un déploiement :

| Approche | Principe | Exemple |
|---|---|---|
| Construction par l'hébergeur | l'hébergeur surveille le dépôt Git, reconstruit l'image et la déploie | Render, Hugging Face Spaces |
| Image publiée dans un registre | la CI publie l'image (ici sur GHCR), l'hébergeur la récupère | Coolify, Dokku, Kubernetes |
| Crochet de déploiement (*deploy hook*) | la CI appelle une URL secrète de l'hébergeur à la fin du pipeline | Render, Coolify, CapRover |

### Veille : où héberger l'image ?

| Solution | Open source | Serveur à fournir | Gratuit | Remarque |
|---|---|---|---|---|
| **Coolify** | oui | oui (un VPS) | logiciel gratuit, serveur payant | interface proche de Heroku, déploie depuis GitHub ou un registre |
| **Dokku** | oui | oui | logiciel gratuit, serveur payant | « mini-Heroku » en ligne de commande, accepte les Dockerfile |
| **CapRover** | oui | oui | logiciel gratuit, serveur payant | interface web, déploiement par image ou par crochet |
| **Render** | non | non | offre gratuite sans carte bancaire | déploie le Dockerfile du dépôt, redéploiement si la CI est verte |
| **Hugging Face Spaces** | non | non | offre gratuite | adapté aux démonstrations d'IA, déploiement par Git |

### Notre choix

Les plateformes **open source** (Coolify, Dokku, CapRover) sont des logiciels à installer sur **son propre
serveur** : elles évitent de dépendre d'un fournisseur, mais nous ne disposons pas de serveur dédié, comme le
souligne l'énoncé. Nous avons donc retenu **Render**, qui offre un hébergement Docker gratuit sans serveur à
gérer. L'image étant standard et déjà publiée sur GHCR, elle pourrait être déployée telle quelle sur Coolify
ou Dokku le jour où un serveur est disponible.

### Notre chaîne CI/CD

```
push sur main ──► CI GitHub Actions ──► qualité ✔ tests ✔ image Docker ✔ ──► image publiée sur GHCR
                                                     │
                                                     └──► Render redéploie l'API (seulement si tout est vert)
```

La configuration Render est décrite dans `render.yaml` (*Blueprint*) : service web Docker, offre gratuite,
contrôle de santé sur `/health`, et `autoDeployTrigger: checksPass` pour ne déployer que si la CI passe.
L'API écoute sur le port fourni par l'hébergeur (variable `PORT`, 8000 par défaut en local).

Mise en place (une seule fois) : se connecter sur [render.com](https://render.com) avec son compte GitHub, donner à
Render l'accès à ce dépôt, puis **New > Blueprint**, choisir le dépôt et cliquer sur **Deploy Blueprint**.

**Limite de l'offre gratuite** : le service s'endort après une période d'inactivité ; la première requête
qui suit peut donc prendre de l'ordre d'une minute, le temps qu'il redémarre.

### API en ligne

| | Adresse |
|---|---|
| API | https://tarification-api.onrender.com |
| Santé | https://tarification-api.onrender.com/health |
| Documentation (Swagger) | https://tarification-api.onrender.com/docs |
| Spécification OpenAPI | https://tarification-api.onrender.com/openapi.json |

Exemple d'appel :

```bash
curl -X POST https://tarification-api.onrender.com/predict \
     -H "Content-Type: application/json" \
     -d @tests/exemple_contrat.json
```

Le service gratuit s'endort après une période d'inactivité : si la première requête met environ une minute
à répondre, c'est normal, les suivantes sont immédiates.

## Organisation du travail

- une branche par fonctionnalité, fusionnée dans `main` par pull request relue par l'autre membre ;
- la CI doit passer avant chaque fusion ;
- les modèles ne sont réentraînés que par `train.py`, et `metadata.json` est commité avec eux.

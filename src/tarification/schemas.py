"""Contrat d'API : format des entrées et des sorties, vérifié automatiquement par Pydantic.

Une entrée invalide (champ manquant, mauvais type, valeur hors liste, corps vide) est rejetée
par FastAPI avec une erreur 422, avant d'atteindre le modèle : l'API ne renvoie jamais d'erreur 500
à cause d'une mauvaise entrée.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

EXEMPLE_CONTRAT = {
    "id_client": "A00000001", "id_vehicule": "V01", "id_contrat": "A00000001-V01",
    "bonus": 0.5, "type_contrat": "Maxi", "duree_contrat": 29,
    "anciennete_info": 9, "freq_paiement": "Biannual", "paiement": "No",
    "utilisation": "Retired", "code_postal": "36233", "conducteur2": "No",
    "age_conducteur1": 85, "age_conducteur2": 0,
    "sex_conducteur1": "M", "sex_conducteur2": None,
    "anciennete_permis1": 62, "anciennete_permis2": 0,
    "anciennete_vehicule": 10, "cylindre_vehicule": 1587, "din_vehicule": 98,
    "essence_vehicule": "Gasoline", "marque_vehicule": "PEUGEOT",
    "modele_vehicule": "306", "debut_vente_vehicule": 10,
    "fin_vente_vehicule": 9, "vitesse_vehicule": 182,
    "type_vehicule": "Tourism", "prix_vehicule": 20700, "poids_vehicule": 1210,
}  # fmt: skip

PositiveInt = Annotated[int, Field(ge=0)]
PositiveFloat = Annotated[float, Field(ge=0)]
OuiNon = Literal["Yes", "No"]
Sexe = Literal["F", "M"]


class Contract(BaseModel):
    """Un contrat d'assurance auto : les colonnes du jeu de données, hors variables cibles."""

    # strict=True : "29" (texte) n'est pas accepté pour un entier, ce qui renvoie une erreur 422
    # extra="ignore" : un champ en plus (par exemple "index") est ignoré
    model_config = ConfigDict(
        strict=True,
        extra="ignore",
        allow_inf_nan=False,
        json_schema_extra={"examples": [EXEMPLE_CONTRAT]},
    )

    # Identifiants : acceptés, mais jamais utilisés pour tarifer (absents du fichier test Kaggle)
    id_client: str | None = None
    id_vehicule: str | None = None
    id_contrat: str | None = None

    bonus: Annotated[float, Field(gt=0, description="Coefficient bonus-malus (0,5 = meilleur bonus)")]
    type_contrat: Literal["Maxi", "Median1", "Median2", "Mini"]
    duree_contrat: PositiveInt
    anciennete_info: PositiveInt
    freq_paiement: Literal["Biannual", "Monthly", "Quarterly", "Yearly"]
    paiement: OuiNon
    utilisation: Literal["AllTrips", "Professional", "Retired", "WorkPrivate"]
    code_postal: Annotated[str, Field(min_length=2, description="Code commune, en texte (ex. 06088)")]
    conducteur2: OuiNon
    age_conducteur1: PositiveInt
    age_conducteur2: PositiveInt
    sex_conducteur1: Sexe
    # Les deux champs nullables sont aussi facultatifs : absent = null.
    # Swagger (et d'autres clients) retire les champs à null des exemples qu'il envoie.
    sex_conducteur2: Sexe | None = Field(
        default=None, description="Peut valoir null (pas de second conducteur)"
    )
    anciennete_permis1: PositiveInt
    anciennete_permis2: PositiveInt
    anciennete_vehicule: PositiveFloat | None = Field(default=None, description="Peut valoir null")
    cylindre_vehicule: PositiveInt
    din_vehicule: PositiveInt
    essence_vehicule: Literal["Diesel", "Gasoline", "Hybrid"]
    marque_vehicule: Annotated[str, Field(min_length=1)]
    modele_vehicule: Annotated[str, Field(min_length=1)]
    debut_vente_vehicule: PositiveInt
    fin_vente_vehicule: PositiveInt
    vitesse_vehicule: PositiveInt
    type_vehicule: Literal["Commercial", "Tourism"]
    prix_vehicule: PositiveInt
    poids_vehicule: PositiveInt


class HealthResponse(BaseModel):
    status: str = Field(examples=["ok"])


class FrequencyResponse(BaseModel):
    frequency: float = Field(ge=0, le=1, description="Probabilité d'avoir un sinistre", examples=[0.12])


class AmountResponse(BaseModel):
    amount: float = Field(ge=0, description="Montant moyen d'un sinistre (€)", examples=[1500.0])


class PremiumResponse(BaseModel):
    frequency: float = Field(ge=0, le=1, examples=[0.12])
    amount: float = Field(ge=0, examples=[1500.0])
    premium: float = Field(ge=0, description="Prime pure = frequency × amount (€)", examples=[180.0])

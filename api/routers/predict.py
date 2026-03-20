"""
predict.py - Endpoint de prédiction du churn.
"""
import pickle
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from api.schemas import CustomerData, PredictionResponse
from src.config import MODEL_FILE, PREPROCESSOR_FILE
from src.feature_engineering import add_features, CATEGORICAL_COLS, NUMERICAL_COLS

router = APIRouter()

# Chargement du modèle et du préprocesseur au démarrage de l'API (une seule fois)
try:
    with open(MODEL_FILE, "rb") as f:
        model = pickle.load(f)
    with open(PREPROCESSOR_FILE, "rb") as f:
        preprocessor = pickle.load(f)
    print("[INFO] Modèle et préprocesseur chargés avec succès.")
except FileNotFoundError as e:
    print(f"[ERREUR] Impossible de charger le modèle : {e}")
    model = None
    preprocessor = None


def _get_risk_level(probability: float) -> tuple[str, str]:
    """Retourne le niveau de risque et un message selon la probabilité."""
    if probability < 0.30:
        return "Faible", f"Ce client a peu de risque de partir ({probability:.0%} de probabilité)."
    elif probability < 0.60:
        return "Moyen", f"Ce client présente un risque modéré de churn ({probability:.0%} de probabilité). Un suivi est conseillé."
    else:
        return "Élevé", f"⚠️ Ce client est à très haut risque de churn ({probability:.0%} de probabilité) ! Une action de rétention est recommandée."


@router.post("/predict", response_model=PredictionResponse, summary="Prédire le churn d'un client")
async def predict_churn(customer: CustomerData):
    """
    Reçoit les données d'un client et retourne :
    - La prédiction (0 = fidèle, 1 = churn)
    - La probabilité de churn
    - Le niveau de risque (Faible / Moyen / Élevé)
    """
    if model is None or preprocessor is None:
        raise HTTPException(
            status_code=503,
            detail="Le modèle de prédiction n'est pas disponible. Entraînez d'abord le modèle."
        )

    # Convertir les données Pydantic en DataFrame pandas
    data_dict = customer.model_dump()
    df = pd.DataFrame([data_dict])

    # Appliquer le feature engineering (mêmes étapes que l'entraînement)
    df = add_features(df)

    # Sélectionner les colonnes dans le bon ordre
    feature_cols = CATEGORICAL_COLS + NUMERICAL_COLS
    df = df[feature_cols]

    # Appliquer le préprocesseur (OneHotEncoding + StandardScaler)
    X_transformed = preprocessor.transform(df)

    # Prédiction
    prediction = int(model.predict(X_transformed)[0])
    probability = float(model.predict_proba(X_transformed)[0][1])

    risk_level, message = _get_risk_level(probability)

    return PredictionResponse(
        churn_prediction=prediction,
        churn_probability=round(probability, 4),
        risk_level=risk_level,
        message=message
    )

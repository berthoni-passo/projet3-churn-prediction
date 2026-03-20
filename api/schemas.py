"""
schemas.py - Modèles Pydantic pour valider les données entrantes de l'API.
"""
from pydantic import BaseModel, Field
from typing import Literal


class CustomerData(BaseModel):
    """
    Représente les données d'un client à évaluer.
    Tous les champs correspondent aux colonnes du dataset Telco Churn.
    """
    # Démographie
    gender: Literal["Male", "Female"] = Field(..., example="Male")
    SeniorCitizen: int = Field(..., ge=0, le=1, example=0, description="0 = Non, 1 = Oui")
    Partner: Literal["Yes", "No"] = Field(..., example="No")
    Dependents: Literal["Yes", "No"] = Field(..., example="No")

    # Contrat et ancienneté
    tenure: int = Field(..., ge=0, le=72, example=12, description="Mois d'ancienneté")
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(..., example="Month-to-month")
    PaperlessBilling: Literal["Yes", "No"] = Field(..., example="Yes")
    PaymentMethod: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ] = Field(..., example="Electronic check")

    # Charges
    MonthlyCharges: float = Field(..., ge=0, example=65.0)
    TotalCharges: float = Field(..., ge=0, example=780.0)

    # Services téléphoniques
    PhoneService: Literal["Yes", "No"] = Field(..., example="Yes")
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(..., example="No")

    # Services Internet
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(..., example="Fiber optic")
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = Field(..., example="No")
    OnlineBackup: Literal["Yes", "No", "No internet service"] = Field(..., example="No")
    DeviceProtection: Literal["Yes", "No", "No internet service"] = Field(..., example="No")
    TechSupport: Literal["Yes", "No", "No internet service"] = Field(..., example="No")
    StreamingTV: Literal["Yes", "No", "No internet service"] = Field(..., example="Yes")
    StreamingMovies: Literal["Yes", "No", "No internet service"] = Field(..., example="Yes")

    class Config:
        json_schema_extra = {
            "example": {
                "gender": "Male", "SeniorCitizen": 0, "Partner": "No",
                "Dependents": "No", "tenure": 12, "PhoneService": "Yes",
                "MultipleLines": "No", "InternetService": "Fiber optic",
                "OnlineSecurity": "No", "OnlineBackup": "No",
                "DeviceProtection": "No", "TechSupport": "No",
                "StreamingTV": "Yes", "StreamingMovies": "Yes",
                "Contract": "Month-to-month", "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 70.35, "TotalCharges": 843.45
            }
        }


class PredictionResponse(BaseModel):
    """Réponse de l'API contenant la prédiction et le niveau de risque."""
    churn_prediction: int = Field(..., description="0 = Client fidèle, 1 = Client à risque")
    churn_probability: float = Field(..., description="Probabilité de churn entre 0 et 1")
    risk_level: str = Field(..., description="Faible / Moyen / Élevé")
    message: str = Field(..., description="Message lisible pour l'interface")

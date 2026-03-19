"""
feature_engineering.py - Création des nouvelles variables (features) pour le modèle.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import pickle
from src.config import PREPROCESSOR_FILE


# --- Définition des colonnes ---
CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod"
]

NUMERICAL_COLS = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
    "ChargesPerMonth", "TenureGroup"
]

TARGET = "Churn"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crée des nouvelles features à partir des colonnes existantes.
    
    Features créées :
    - ChargesPerMonth : ratio TotalCharges / tenure (évite division par 0)
    - TenureGroup : ancienneté segmentée en 4 groupes (0-12, 13-24, 25-48, 49+)
    """
    df = df.copy()
    
    # Ratio charges mensuelles réelles vs tenure (indicateur de fidélité financière)
    df["ChargesPerMonth"] = df["TotalCharges"] / df["tenure"].replace(0, 1)
    
    # Segmentation ancienneté
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, float("inf")],
        labels=[0, 1, 2, 3],   # 0=nouveaux, 3=très fidèles
        include_lowest=True
    ).astype(int)
    
    print(f"[INFO] Features créées : ChargesPerMonth, TenureGroup.")
    return df


def build_preprocessor() -> ColumnTransformer:
    """
    Construit un préprocesseur sklearn :
    - OneHotEncoding pour les colonnes catégorielles
    - StandardScaler pour les colonnes numériques
    """
    cat_pipeline = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    num_pipeline = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])
    
    preprocessor = ColumnTransformer(transformers=[
        ("cat", cat_pipeline, CATEGORICAL_COLS),
        ("num", num_pipeline, NUMERICAL_COLS),
    ])
    
    return preprocessor


def prepare_data(df: pd.DataFrame, fit: bool = True, preprocessor=None):
    """
    Applique le feature engineering et le préprocesseur.
    
    Args:
        df: DataFrame nettoyé
        fit: Si True (entraînement), ajuste le preprocesseur et le sauvegarde
             Si False (inférence), charge et utilise le preprocesseur sauvegardé
        preprocessor: Optionnel, passer un preprocesseur existant
        
    Returns:
        X, y, preprocessor
    """
    df = add_features(df)
    
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    
    if fit:
        preprocessor = build_preprocessor()
        X_transformed = preprocessor.fit_transform(X)
        # Sauvegarder le preprocesseur pour l'inférence
        with open(PREPROCESSOR_FILE, "wb") as f:
            pickle.dump(preprocessor, f)
        print(f"[INFO] Preprocesseur sauvegardé : {PREPROCESSOR_FILE}")
    else:
        if preprocessor is None:
            with open(PREPROCESSOR_FILE, "rb") as f:
                preprocessor = pickle.load(f)
        X_transformed = preprocessor.transform(X)
    
    return X_transformed, y, preprocessor

"""
config.py - Chemins et paramètres globaux du projet.
"""
import os
from pathlib import Path

# Dossier racine du projet (le dossier qui contient ce fichier src/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Chemins des données
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

# Fichiers
RAW_DATA_FILE = DATA_RAW_DIR / "telco_churn.csv"
PROCESSED_DATA_FILE = DATA_PROCESSED_DIR / "churn_processed.parquet"
MODEL_FILE = MODELS_DIR / "churn_model.pkl"
PREPROCESSOR_FILE = MODELS_DIR / "preprocessor.pkl"

# Paramètres du modèle XGBoost (à ajuster si besoin)
MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "use_label_encoder": False,
    "eval_metric": "logloss",
    "random_state": 42,
}

# Colonne cible
TARGET = "Churn"

# Créer les dossiers si manquants
DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

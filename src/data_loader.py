"""
data_loader.py - Chargement et nettoyage de base du dataset Telco Churn.
"""
import pandas as pd
import numpy as np
from src.config import RAW_DATA_FILE


def load_raw_data() -> pd.DataFrame:
    """
    Charge le fichier CSV brut depuis data/raw/telco_churn.csv.
    Renvoie un DataFrame pandas nettoyé.
    """
    print(f"[INFO] Chargement des données depuis : {RAW_DATA_FILE}")
    df = pd.read_csv(RAW_DATA_FILE)
    print(f"[INFO] Dataset chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes.")
    df = _clean_data(df)
    return df


def _clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nettoyage de base :
    - Suppression de la colonne customerID (inutile pour le ML)
    - Correction du type de TotalCharges (parfois chargé en string)
    - Suppression des lignes avec des valeurs manquantes
    - Encodage de la cible Churn en 0/1
    """
    # On supprime l'identifiant client - pas utile pour la prédiction
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # TotalCharges peut être une chaîne de caractères dans ce dataset
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Supprimer les ~11 lignes qui ont un TotalCharges vide (nouveaux clients)
    rows_before = len(df)
    df = df.dropna(subset=["TotalCharges"])
    rows_after = len(df)
    print(f"[INFO] {rows_before - rows_after} lignes supprimées (TotalCharges vide).")

    # Encoder la cible : Yes -> 1, No -> 0
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    
    print(f"[INFO] Distribution du churn : {df['Churn'].value_counts().to_dict()}")
    return df

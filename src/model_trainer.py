"""
model_trainer.py - Entraînement du modèle XGBoost et sauvegarde.

Usage :
    python -m src.model_trainer
"""
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, roc_auc_score,
    confusion_matrix, f1_score
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

from src.config import MODEL_FILE, MODEL_PARAMS
from src.data_loader import load_raw_data
from src.feature_engineering import prepare_data


def train():
    print("=" * 60)
    print("    PIPELINE D'ENTRAÎNEMENT - CHURN PREDICTION")
    print("=" * 60)

    # 1. Charger les données brutes
    df = load_raw_data()

    # 2. Feature engineering + préprocesseur
    print("\n[STEP 2] Feature Engineering...")
    X, y, preprocessor = prepare_data(df, fit=True)
    print(f"         Shape après transformations : {X.shape}")
    print(f"         Distribution cible : {dict(pd.Series(y).value_counts())}")

    # 3. Séparation train/test (stratifiée pour respecter le ratio churn/non-churn)
    print("\n[STEP 3] Séparation Train/Test (80/20 stratifiée)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Rééquilibrage avec SMOTE (le churn est minoritaire ~26%)
    print("\n[STEP 4] Application de SMOTE pour équilibrer les classes...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"         Avant SMOTE : {dict(pd.Series(y_train).value_counts())}")
    print(f"         Après SMOTE : {dict(pd.Series(y_train_res).value_counts())}")

    # 5. Entraînement XGBoost
    print("\n[STEP 5] Entraînement du modèle XGBoost...")
    model = XGBClassifier(**MODEL_PARAMS)
    model.fit(
        X_train_res, y_train_res,
        eval_set=[(X_test, y_test)],
        verbose=50
    )

    # 6. Évaluation sur le jeu de test
    print("\n[STEP 6] Évaluation des performances...")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)
    
    print(f"\n  ➡️  ROC-AUC Score : {auc:.4f}")
    print(f"  ➡️  F1-Score      : {f1:.4f}")
    print("\n  Rapport de classification :")
    print(classification_report(y_test, y_pred, target_names=["Non-Churn", "Churn"]))
    
    print("  Matrice de confusion :")
    cm = confusion_matrix(y_test, y_pred)
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}  TP={cm[1,1]}")

    # 7. Validation croisée (pour vérifier qu'on n'est pas en overfitting)
    print("\n[STEP 7] Validation croisée (5-fold) sur les données d'entraînement...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        XGBClassifier(**MODEL_PARAMS), X_train, y_train,
        cv=cv, scoring="roc_auc"
    )
    print(f"  ➡️  CV AUC moyen : {cv_scores.mean():.4f} (± {cv_scores.std():.4f})")

    # 8. Sauvegarde du modèle
    print(f"\n[STEP 8] Sauvegarde du modèle → {MODEL_FILE}")
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)

    print("\n✅ Entraînement terminé ! Modèle sauvegardé avec succès.")
    print(f"   Fichier : {MODEL_FILE}")
    print("=" * 60)
    return model


if __name__ == "__main__":
    train()

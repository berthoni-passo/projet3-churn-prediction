# Plan d'Implémentation : Projet MLOps - Prédiction de Churn

## Description de l'Objectif
Vous souhaitez ajouter un troisième projet (Prédiction de Churn Client - Télécoms) à votre portfolio (déployé sur EC2).
Conformément à vos directives, nous allons suivre **exactement la structure recommandée** par le dépôt GitHub officiel du projet (`01-churn-prediction-telecom`).
**Méthodologie** : Je vais générer les fichiers de code dans le dossier local `projet3_portfolio`. **Je n'exécuterai aucune commande serveur/python**. Ce sera à vous d'analyser le code généré, de créer votre environnement virtuel, de télécharger les données depuis Kaggle et de lancer l'entraînement/déploiement.

## Structure du Code à Générer

```text
projet3_portfolio/
├── requirements.txt         # Dépendances (FastAPI, Streamlit, xgboost, mlflow, etc.)
├── Dockerfile               # Conteneur pour l'API et le dashboard
├── docker-compose.yml       # Orchestration locale et serveur
├── data/
│   ├── raw/                 # Dossier où vous placerez 'telco_churn.csv' (téléchargé de Kaggle)
│   ├── processed/           # Données après feature engineering
│   └── README.md            # Instructions pour obtenir les données
├── src/
│   ├── config.py            # Chemins et paramètres globaux
│   ├── data_loader.py       # Chargement et nettoyage de base
│   ├── feature_engineering.py # Création des ratios et encodage (SHAP/SMOTE)
│   ├── model_trainer.py     # Entraînement XGBoost avec suivi MLflow
│   └── predictor.py         # Inférence et chargement du modèle
├── api/
│   ├── main.py              # Application FastAPI
│   ├── schemas.py           # Modèles Pydantic pour valider l'entrée
│   └── routers/
│       ├── predict.py       # Endpoint de prédiction
│       └── health.py        # Endpoint de vérification (healthcheck)
├── dashboards/
│   └── streamlit_app.py     # Interface utilisateur Streamlit
└── models/                  # Dossier pour sauvegarder les classifieurs et préprocesseurs
```

## Étapes que VOUS aurez à exécuter (Mode d'emploi)

1. **Installation** : Créer un `venv` et `pip install -r requirements.txt`.
2. **Données** : Télécharger le dataset depuis Kaggle vers `data/raw/telco_churn.csv`.
3. **Entraînement** : Analyser puis exécuter `python src/model_trainer.py`.
4. **Lancement API** : Lancer `uvicorn api.main:app --reload`.
5. **Dashboard** : Lancer `streamlit run dashboards/streamlit_app.py`.
6. **Déploiement EC2** : Vous copierez ce dossier sur votre EC2 et lancerez `docker-compose up -d`.
7. **Portfolio** : Vous ajouterez ce projet dans la base Oracle de votre site.

## User Review Required
> [!IMPORTANT]
> J'ai aligné le plan avec l'architecture exacte du GitHub. Vous pouvez le consulter en détail ci-dessus.
> Si ce plan et cette méthode de travail (je prépare les fichiers, vous analysez et exécutez) vous conviennent, je commencerai à rédiger les scripts [requirements.txt](file:///c:/Users/Asus/Documents/projet/projet3_portfolio/requirements.txt), l'architecture des dossiers, et le pipeline de Machine Learning (`src/`).

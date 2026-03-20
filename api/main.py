"""
main.py - Point d'entrée principal de l'API FastAPI.

Lancement :
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Documentation interactive disponible sur :
    http://localhost:8000/docs
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routers import predict, health

# --- Création de l'application FastAPI ---
app = FastAPI(
    title="Churn Prediction API",
    description="""
    ## 🎯 API de Prédiction de Churn Client - Télécoms
    
    Cette API prédit la probabilité qu'un client quitte l'opérateur télécom
    en se basant sur ses caractéristiques (contrat, services, charges...).
    
    ### Endpoints disponibles :
    - **POST /predict** : Soumettre les données d'un client et obtenir la prédiction
    - **GET /health** : Vérifier l'état de l'API
    """,
    version="1.0.0",
)

# --- CORS (pour autoriser le dashboard Streamlit à interroger l'API) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En production, remplacer par l'URL exacte de ton Streamlit
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Inclusion des routers ---
app.include_router(health.router, tags=["Monitoring"])
app.include_router(predict.router, prefix="/api/v1", tags=["Prédiction"])


@app.get("/", tags=["Root"])
async def root():
    return {
        "message": "Bienvenue sur l'API de Prédiction de Churn !",
        "docs": "/docs",
        "health": "/health"
    }

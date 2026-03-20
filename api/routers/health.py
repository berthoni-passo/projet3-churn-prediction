"""
health.py - Endpoint de healthcheck pour vérifier que l'API est opérationnelle.
"""
from fastapi import APIRouter
from datetime import datetime

router = APIRouter()


@router.get("/health", summary="Vérifier l'état de l'API")
async def health_check():
    """Retourne le statut de l'API. Utilisé par Docker/EC2 pour surveiller le service."""
    return {
        "status": "ok",
        "service": "Churn Prediction API",
        "timestamp": datetime.utcnow().isoformat()
    }

# Utiliser une image Python officielle (légère)
FROM python:3.11-slim

# Définir le dossier de travail dans le conteneur
WORKDIR /app

# Copier uniquement le fichier requirements d'abord (pour profiter du cache Docker)
COPY requirements.txt .

# Mettre à jour pip et installer les dépendances
# (On évite d'installer les dépendances liées à l'interface Streamlit vu qu'elle s'exécutera ailleurs)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copier le code local vers le conteneur
COPY api/ ./api
COPY src/ ./src
COPY models/ ./models

# Exposer le port de l'API
EXPOSE 8000

# Commande par défaut pour démarrer le serveur FastAPI
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

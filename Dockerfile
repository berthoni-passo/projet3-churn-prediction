# Utiliser une image Python officielle (légère)
FROM python:3.11-slim

# Définition du dossier de travail dans le conteneur
WORKDIR /app

# Copie du fichier requirements d'abord (pour profiter du cache Docker)
COPY requirements.txt .

# Mise à jour de pip et installation des dépendances
# (On évite d'installer les dépendances liées à l'interface Streamlit vu qu'elle s'exécutera ailleurs)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copie du code local vers le conteneur
COPY api/ ./api
COPY src/ ./src
COPY models/ ./models

# Exposer le port de l'API
EXPOSE 8000

# Commande pour démarrer le serveur FastAPI
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

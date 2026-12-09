# Image de l'API FastAPI - Atelier 6
FROM python:3.12-slim

# libgomp1 : bibliothèque système dont XGBoost a besoin
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) Les dépendances d'abord (Docker les garde en cache tant qu'elles ne changent pas)
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# 2) Puis uniquement les fichiers utiles à l'API
COPY model_pipeline.py app.py model.joblib diabetic_data.csv ./

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

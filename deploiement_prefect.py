"""Étape 05 : déploiement des flows Prefect, avec une planification quotidienne.

Terminal 1 : prefect server start
Terminal 2 : prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
             python deploiement_prefect.py
Terminal 3 : prefect deployment ls
             prefect deployment run 'all/ml-pipeline-all'
"""

from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import flow_all, flow_code, flow_evaluate, flow_train

# Tous les jours à 02:00, heure de Tunis
CHAQUE_JOUR_2H = Cron("0 2 * * *", timezone="Africa/Tunis")

if __name__ == "__main__":
    deploiement_all = flow_all.to_deployment(
        name="ml-pipeline-all",
        tags=["mlops", "full-pipeline"],
        schedule=CHAQUE_JOUR_2H,
        description="Pipeline complet, lancé automatiquement chaque jour à 02:00.",
    )
    deploiement_code = flow_code.to_deployment(
        name="ml-pipeline-code",
        tags=["mlops", "qa"],
        description="Formatage, qualité, sécurité et tests unitaires.",
    )
    deploiement_train = flow_train.to_deployment(
        name="ml-pipeline-train",
        tags=["mlops", "training"],
        description="Préparation des données, entraînement et sauvegarde du modèle.",
    )
    deploiement_evaluate = flow_evaluate.to_deployment(
        name="ml-pipeline-evaluate",
        tags=["mlops", "evaluation"],
        description="Chargement du modèle sauvegardé et évaluation.",
    )

    # serve() enregistre les déploiements sur le serveur, puis attend les demandes
    serve(deploiement_all, deploiement_code, deploiement_train, deploiement_evaluate)

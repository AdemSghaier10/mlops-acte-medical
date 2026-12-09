"""Atelier 3 : orchestration du pipeline ML avec Prefect."""

import argparse
import subprocess
import sys
import time

import httpx
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

import model_pipeline as mp

DATA_PATH = "diabetic_data.csv"
MODEL_PATH = "model.joblib"
# Seuls les fichiers du projet sont analysés (sinon tout venv/ serait scanné)
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_command(command):
    """Lance une commande, affiche sa sortie dans les logs et renvoie le code retour (0 = OK)."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    output = (result.stdout + result.stderr).strip()
    if output:
        logger.info(output)
    return result.returncode


# --- 2.1 Les tâches ----------------------------------------------------------


@task(name="0. Récupérer le projet (git pull)")
def tache0_recuperer_projet():
    """Récupère la dernière version du projet depuis le repo Git distant (GitHub)."""
    code = run_command(["git", "pull"])
    if code != 0:
        raise RuntimeError("git pull a échoué : vérifier le repo distant et la connexion")


@task(name="1. Installer les dépendances")
def tache1_installer_dependances():
    """Installe les bibliothèques listées dans requirements.txt."""
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True
    )
    get_run_logger().info("Dépendances installées")


@task(name="2. Préparation des données", cache_policy=NO_CACHE)
def tache2_preparer_donnees(data_path=DATA_PATH):
    """Charge, nettoie, encode et sépare les données."""
    X_train, X_test, y_train, y_test = mp.prepare_data(data_path)
    get_run_logger().info("Train : %s | Test : %s", X_train.shape, X_test.shape)
    return X_train, X_test, y_train, y_test


@task(name="3. Entraînement du modèle", cache_policy=NO_CACHE)
def tache3_entrainer_modele(X_train, y_train):
    """Entraîne XGBoost et choisit le seuil sur le train."""
    model = mp.train_model(X_train, y_train)
    threshold = mp.find_threshold(model, X_train, y_train)
    get_run_logger().info("Seuil retenu : %s", threshold)
    return model, threshold


@task(name="4. Sauvegarde du modèle", cache_policy=NO_CACHE)
def tache4_sauvegarder_modele(model, features, threshold, path=MODEL_PATH):
    """Sauvegarde le modèle, les colonnes et le seuil avec joblib."""
    mp.save_model(model, features, threshold, path)


@task(name="5. Chargement du modèle", cache_policy=NO_CACHE)
def tache5_charger_modele(path=MODEL_PATH):
    """Recharge le modèle sauvegardé."""
    return mp.load_model(path)


@task(name="6. Évaluation du modèle", cache_policy=NO_CACHE)
def tache6_evaluer_modele(model, X_test, y_test, threshold):
    """Calcule les métriques sur le test et les affiche dans les logs."""
    metrics = mp.evaluate_model(model, X_test, y_test, threshold)
    for name, value in metrics.items():
        get_run_logger().info("%s = %.3f", name, value)
    return metrics


@task(name="7. Suivi MLflow", cache_policy=NO_CACHE)
def tache7_suivi_mlflow(model, threshold, metrics, X_example):
    """Enregistre le run dans MLflow : paramètres, métriques, modèle et model.joblib."""
    run_id = mp.log_run_mlflow(
        model, threshold, metrics, X_example, artifacts=[MODEL_PATH], run_name="prefect-all"
    )
    get_run_logger().info("Run MLflow enregistré : %s (voir http://127.0.0.1:5000)", run_id)
    return run_id


# --- Étape 04 : tâches liées au code ---------------------------------------


@task(name="Code 1. Formatage")
def tache_formatage_code():
    """Formate le code automatiquement avec black."""
    run_command([sys.executable, "-m", "black", "--line-length", "100"] + CODE_FILES)


@task(name="Code 2. Qualité")
def tache_qualite_code():
    """Vérifie le style et les erreurs avec flake8."""
    code = run_command([sys.executable, "-m", "flake8", "--max-line-length", "100"] + CODE_FILES)
    get_run_logger().info("Qualité : %s", "OK" if code == 0 else "problèmes trouvés")


@task(name="Code 3. Sécurité")
def tache_securite_code():
    """Cherche les failles de sécurité avec bandit (gravité moyenne et haute)."""
    code = run_command([sys.executable, "-m", "bandit", "-ll", "-q"] + CODE_FILES)
    get_run_logger().info("Sécurité : %s", "OK" if code == 0 else "problèmes trouvés")


@task(name="Code 4. Tests unitaires")
def tache_tests_unitaires():
    """Lance les tests unitaires du dossier tests/ avec pytest."""
    code = run_command([sys.executable, "-m", "pytest", "tests", "-q"])
    if code != 0:
        raise RuntimeError("Des tests unitaires ont échoué")


# --- Atelier 4 : lancement de l'API --------------------------------------------


@task(name="API. Lancer FastAPI")
def tache_lancer_api():
    """Lance l'API FastAPI (app.py) avec uvicorn sur le port 8000. Ctrl+C pour l'arrêter."""
    host = "0.0.0.0"  # nosec B104 - voulu : accessible depuis Windows (et Docker plus tard)
    get_run_logger().info("API disponible sur http://127.0.0.1:8000/docs (Ctrl+C pour arrêter)")
    subprocess.run(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", host, "--port", "8000"],
        check=False,
    )


@task(name="MLflow. Lancer l'interface")
def tache_lancer_mlflow_ui():
    """Lance l'interface MLflow (base SQLite mlflow.db) sur le port 5000. Ctrl+C pour l'arrêter."""
    # 0.0.0.0 voulu : interface accessible depuis Windows
    host = "0.0.0.0"  # nosec B104
    get_run_logger().info("Interface MLflow sur http://127.0.0.1:5000 (Ctrl+C pour arrêter)")
    subprocess.run(
        [sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", mp.MLFLOW_TRACKING_URI,
         "--host", host, "--port", "5000"],
        check=False,
    )


# --- Atelier 6 : tâches Docker ---------------------------------------------------

DOCKER_IMAGE = "adem_sghaier_4das_i10_mlops"
DOCKER_HUB_IMAGE = "ademsghaier4/adem_sghaier_4das_i10_mlops:latest"
CONTAINER_NAME = "api_acte"


@task(name="Docker 1. Récupérer le meilleur modèle MLflow")
def tache_docker_modele_mlflow():
    """Met dans model.joblib l'artefact du meilleur run MLflow (il sera copié dans l'image)."""
    best = mp.get_best_model_from_mlflow(MODEL_PATH)
    get_run_logger().info(
        "Meilleur run MLflow %s : AUC %.3f, F1 %.3f", best["run_id"][:8], best["auc"], best["f1"]
    )


@task(name="Docker 2. Construire l'image")
def tache_docker_build():
    """Construit l'image Docker à partir du Dockerfile."""
    if run_command(["docker", "build", "-t", DOCKER_IMAGE, "."]) != 0:
        raise RuntimeError("docker build a échoué")


@task(name="Docker 3. Pousser l'image sur Docker Hub")
def tache_docker_push():
    """Tague l'image avec le nom Docker Hub puis l'envoie (docker login déjà fait)."""
    run_command(["docker", "tag", DOCKER_IMAGE, DOCKER_HUB_IMAGE])
    if run_command(["docker", "push", DOCKER_HUB_IMAGE]) != 0:
        raise RuntimeError("docker push a échoué : vérifier docker login")


@task(name="Docker 4. Lancer le conteneur")
def tache_docker_run():
    """Remplace le conteneur api_acte par la nouvelle image et vérifie que l'API répond."""
    run_command(["docker", "rm", "-f", CONTAINER_NAME])
    commande = ["docker", "run", "-d", "--name", CONTAINER_NAME, "-p", "8000:8000"]
    if run_command(commande + [DOCKER_HUB_IMAGE]) != 0:
        raise RuntimeError("docker run a échoué : le port 8000 est-il déjà utilisé ?")
    for _ in range(30):
        try:
            if httpx.get("http://127.0.0.1:8000/", timeout=2).status_code == 200:
                get_run_logger().info("API du conteneur en ligne : http://127.0.0.1:8000/docs")
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise RuntimeError("Le conteneur a démarré mais l'API ne répond pas (docker logs api_acte)")


# --- 2.2 Les flows -----------------------------------------------------------


@flow(name="code")
def flow_code():
    """Étape 04 : formatage, qualité, sécurité et tests unitaires."""
    tache_formatage_code()
    tache_qualite_code()
    tache_securite_code()
    tache_tests_unitaires()


@flow(name="all")
def flow_all(data_path=DATA_PATH):
    """Tâche 1, flow code, puis tâches 2-3-4-6."""
    tache0_recuperer_projet()
    tache1_installer_dependances()
    flow_code()
    X_train, X_test, y_train, y_test = tache2_preparer_donnees(data_path)
    model, threshold = tache3_entrainer_modele(X_train, y_train)
    tache4_sauvegarder_modele(model, X_train.columns, threshold)
    metrics = tache6_evaluer_modele(model, X_test, y_test, threshold)
    tache7_suivi_mlflow(model, threshold, metrics, X_test.head(5))
    return metrics


@flow(name="train")
def flow_train(data_path=DATA_PATH):
    """Tâches 2-3-4 : préparation, entraînement (puis sauvegarde)."""
    X_train, _, y_train, _ = tache2_preparer_donnees(data_path)
    model, threshold = tache3_entrainer_modele(X_train, y_train)
    tache4_sauvegarder_modele(model, X_train.columns, threshold)


@flow(name="evaluate")
def flow_evaluate(data_path=DATA_PATH):
    """Tâches 2-5-6 : préparation (pour le test), chargement, évaluation."""
    _, X_test, _, y_test = tache2_preparer_donnees(data_path)
    artifacts = tache5_charger_modele()
    X_test = X_test.reindex(columns=artifacts["features"], fill_value=0)
    return tache6_evaluer_modele(artifacts["model"], X_test, y_test, artifacts["threshold"])


@flow(name="api")
def flow_api():
    """Atelier 4 : lance l'API FastAPI."""
    tache_lancer_api()


@flow(name="mlflow")
def flow_mlflow():
    """Atelier 5 : lance l'interface MLflow."""
    tache_lancer_mlflow_ui()


@flow(name="cd")
def flow_cd():
    """Atelier 6 : déploiement continu (modèle MLflow, image, Docker Hub, conteneur)."""
    tache_docker_modele_mlflow()
    tache_docker_build()
    tache_docker_push()
    tache_docker_run()


# --- 2.3 Le script -----------------------------------------------------------

FLOWS = {
    "all": flow_all,
    "code": flow_code,
    "train": flow_train,
    "entrainement": flow_train,
    "evaluate": flow_evaluate,
    "api": flow_api,
    "mlflow": flow_mlflow,
    "cd": flow_cd,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all", help="flow à lancer")
    args = parser.parse_args()
    FLOWS[args.flow]()

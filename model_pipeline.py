"""Pipeline ML : le patient aura-t-il au moins un acte médical pendant son séjour ?

Données : Diabetes 130-US hospitals (diabetic_data.csv).
Cible   : acte = 1 si num_procedures >= 1, sinon 0 (classification binaire).
Modèle  : XGBoost avec les réglages trouvés par GridSearchCV dans le notebook.
"""

import shutil
import tempfile

import joblib
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.base import clone
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from xgboost import XGBClassifier

# --- Constantes reprises des notebooks -------------------------------------

# Variables connues dès l'admission du patient (tout le reste = fuite de données)
ADMISSION_COLS = [
    "race",
    "gender",
    "age",
    "admission_type_id",
    "admission_source_id",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "diag_1",
    "diag_2",
    "diag_3",
    "number_diagnoses",
]
VISIT_COLS = ["number_outpatient", "number_emergency", "number_inpatient"]
DIAG_COLS = ["diag_1", "diag_2", "diag_3"]
ONE_HOT_COLS = ["race", "admission_type_id", "admission_source_id"] + DIAG_COLS

AGE_MAP = {
    "[0-10)": 5,
    "[10-20)": 15,
    "[20-30)": 25,
    "[30-40)": 35,
    "[40-50)": 45,
    "[50-60)": 55,
    "[60-70)": 65,
    "[70-80)": 75,
    "[80-90)": 85,
    "[90-100)": 95,
}
ADMISSION_MAP = {1: "Urgence", 2: "Urgence", 7: "Urgence", 3: "Programmee"}
SOURCE_MAP = {7: "Urgences", 1: "Medecin", 2: "Medecin", 3: "Medecin"}

# Meilleurs réglages trouvés par GridSearchCV (notebook, partie 7)
BEST_PARAMS = {
    "n_estimators": 600,
    "learning_rate": 0.03,
    "max_depth": 5,
    "min_child_weight": 10,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "random_state": 42,
}
# Seuil de décision choisi sur le train (notebook, partie 9)
THRESHOLD = 0.55


# --- Préparation des données ------------------------------------------------


def load_data(data_path):
    """Charge le CSV brut. Les '?' sont lus comme valeurs manquantes."""
    return pd.read_csv(data_path, na_values="?", keep_default_na=False, low_memory=False)


def clean_data(df):
    """Nettoie les lignes : doublons, valeurs manquantes, valeurs incohérentes.

    Returns:
        DataFrame avec une ligne par patient, sans valeur manquante utile.
    """
    df = df.sort_values("encounter_id")
    df = df.drop_duplicates(subset="patient_nbr", keep="first")  # 1er séjour par patient
    df["race"] = df["race"].fillna(df["race"].mode()[0])  # imputation most_frequent
    df = df.dropna(subset=DIAG_COLS)  # lignes sans diagnostic
    df = df[df["gender"] != "Unknown/Invalid"]  # valeur incohérente
    return df


def famille_diag(code):
    """Transforme un code de diagnostic ICD-9 en grande famille de maladies."""
    code = str(code)
    if code.startswith(("V", "E")):
        return "Autre"
    code = float(code)
    if 390 <= code <= 459 or code == 785:
        return "Circulatoire"
    if 460 <= code <= 519 or code == 786:
        return "Respiratoire"
    if 520 <= code <= 579 or code == 787:
        return "Digestif"
    if int(code) == 250:
        return "Diabete"
    if 800 <= code <= 999:
        return "Blessure"
    if 710 <= code <= 739:
        return "Musculaire"
    if 580 <= code <= 629 or code == 788:
        return "Urinaire"
    if 140 <= code <= 239:
        return "Tumeur"
    return "Autre"


def transform_features(df):
    """Garde les variables de l'admission et les encode en nombres.

    Fonctionne aussi sur un seul patient (utile pour l'API de l'Atelier 4).

    Returns:
        DataFrame X, uniquement numérique.
    """
    X = df[ADMISSION_COLS].copy()
    X["gender"] = X["gender"].map({"Female": 0, "Male": 1})  # binaire
    X["age"] = X["age"].map(AGE_MAP)  # ordinal
    for col in VISIT_COLS:
        X[col] = np.log1p(X[col])  # réduit les outliers
    X["admission_type_id"] = X["admission_type_id"].map(ADMISSION_MAP).fillna("Autre")
    X["admission_source_id"] = X["admission_source_id"].map(SOURCE_MAP).fillna("Autre")
    for col in DIAG_COLS:
        X[col] = X[col].apply(famille_diag)
    X = pd.get_dummies(X, columns=ONE_HOT_COLS, dtype=int)  # one-hot
    return X


def prepare_data(data_path, test_size=0.2, random_state=42):
    """Charge, nettoie, crée la cible, encode et sépare train / test.

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    df = clean_data(load_data(data_path))
    y = (df["num_procedures"] >= 1).astype(int)  # cible : au moins un acte
    X = transform_features(df)
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


# --- Modèle ------------------------------------------------------------------


def train_model(X_train, y_train, params=None):
    """Entraîne XGBoost (par défaut avec les meilleurs réglages du notebook)."""
    model = XGBClassifier(**(params or BEST_PARAMS))
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, threshold=THRESHOLD):
    """Calcule les métriques du notebook sur le test.

    Returns:
        dict: auc, accuracy, balanced_accuracy, precision, recall, f1
    """
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = {
        "auc": roc_auc_score(y_test, proba),
        "accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
    }
    for name, value in metrics.items():
        print(f"{name:18s}: {value:.3f}")
    return metrics


def save_model(model, features, threshold=THRESHOLD, path="model.joblib"):
    """Sauvegarde le modèle, la liste des colonnes et le seuil dans un fichier."""
    joblib.dump({"model": model, "features": list(features), "threshold": threshold}, path)
    print(f"Modèle sauvegardé dans {path}")


def load_model(path="model.joblib"):
    """Charge le modèle sauvegardé.

    Returns:
        dict: model, features, threshold
    """
    artifacts = joblib.load(path)
    print(f"Modèle chargé depuis {path}")
    return artifacts


def predict(artifacts, X):
    """Prédit pour de nouveaux patients déjà encodés par transform_features().

    Returns:
        tuple: classes prédites (0/1), probabilités d'acte
    """
    X = X.reindex(columns=artifacts["features"], fill_value=0)  # mêmes colonnes qu'au train
    proba = artifacts["model"].predict_proba(X)[:, 1]
    pred = (proba >= artifacts["threshold"]).astype(int)
    return pred, proba


# --- Optimisation (optionnel, plus long) --------------------------------------

# Grille utilisée par GridSearchCV dans le notebook (partie 7)
PARAM_GRID = {
    "n_estimators": [300, 600],
    "learning_rate": [0.03, 0.06],
    "max_depth": [3, 5],
}


def make_cv():
    """Validation croisée stratifiée à 5 plis (sur le train uniquement)."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def tune_model(X_train, y_train):
    """Relance GridSearchCV et renvoie le meilleur XGBoost (réentraîné sur tout le train)."""
    base = XGBClassifier(min_child_weight=10, subsample=0.8, colsample_bytree=0.7, random_state=42)
    search = GridSearchCV(base, PARAM_GRID, scoring="roc_auc", cv=make_cv(), n_jobs=-1)
    search.fit(X_train, y_train)
    print("Meilleurs réglages :", search.best_params_)
    print(f"AUC validation     : {search.best_score_:.3f}")
    return search.best_estimator_


def find_threshold(model, X_train, y_train):
    """Choisit le seuil qui maximise l'accuracy équilibrée, sans toucher au test.

    Chaque patient du train est prédit par un modèle qui ne l'a pas vu
    (cross_val_predict), comme dans le notebook (partie 9).
    """
    proba = cross_val_predict(clone(model), X_train, y_train, cv=make_cv(), method="predict_proba")[
        :, 1
    ]
    thresholds = np.arange(0.30, 0.71, 0.01)
    scores = [balanced_accuracy_score(y_train, proba >= s) for s in thresholds]
    return round(float(thresholds[np.argmax(scores)]), 2)


# --- Atelier 5 : suivi des expériences avec MLflow ---------------------------

MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT = "acte_medical_xgboost"


def setup_mlflow(tracking_uri=MLFLOW_TRACKING_URI, experiment=MLFLOW_EXPERIMENT):
    """Configure MLflow : où enregistrer (base SQLite) et dans quelle expérience."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)


def log_run_mlflow(model, threshold, metrics, X_example=None, artifacts=(), run_name=None):
    """Enregistre un entraînement dans MLflow : hyperparamètres, seuil, métriques, modèle.

    Returns:
        str: identifiant du run MLflow
    """
    setup_mlflow()
    with mlflow.start_run(run_name=run_name) as run:
        for name in BEST_PARAMS:
            mlflow.log_param(name, model.get_params()[name])
        mlflow.log_param("threshold", threshold)
        for name, value in metrics.items():
            mlflow.log_metric(name, float(value))
        mlflow.xgboost.log_model(model, name="model", input_example=X_example)
        for path in artifacts:
            mlflow.log_artifact(str(path))
    return run.info.run_id


def get_best_model_from_mlflow(dest="model.joblib"):
    """Copie dans dest le model.joblib du meilleur run MLflow (AUC, puis F1).

    Returns:
        dict: run_id, auc et f1 du run choisi
    """
    setup_mlflow()
    best = mlflow.search_runs(
        experiment_names=[MLFLOW_EXPERIMENT],
        order_by=["metrics.auc DESC", "metrics.f1 DESC"],
        max_results=1,
    )
    run_id = best.loc[0, "run_id"]
    with tempfile.TemporaryDirectory() as dossier:
        path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="model.joblib", dst_path=dossier
        )
        shutil.copy(path, dest)
    return {"run_id": run_id, "auc": best.loc[0, "metrics.auc"], "f1": best.loc[0, "metrics.f1"]}

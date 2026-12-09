"""Atelier 4 : exposition de la fonction predict() via FastAPI.

Lancer l'API :
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
Documentation interactive (Swagger) :
    http://127.0.0.1:8000/docs
"""

from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import model_pipeline as mp

MODEL_PATH = Path("model.joblib")

app = FastAPI(
    title="API Acte médical",
    description="Prédit, dès l'admission, si un patient aura au moins un acte médical.",
    version="1.0",
)


class Patient(BaseModel):
    """Informations connues à l'admission du patient."""

    race: Literal["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"] = "Caucasian"
    gender: Literal["Female", "Male"] = "Female"
    age: Literal[
        "[0-10)",
        "[10-20)",
        "[20-30)",
        "[30-40)",
        "[40-50)",
        "[50-60)",
        "[60-70)",
        "[70-80)",
        "[80-90)",
        "[90-100)",
    ] = "[70-80)"
    admission_type_id: int = Field(3, description="1, 2, 7 = urgence ; 3 = programmée ; autre")
    admission_source_id: int = Field(1, description="7 = urgences ; 1, 2, 3 = médecin ; autre")
    number_outpatient: int = Field(0, ge=0, description="Consultations l'année précédente")
    number_emergency: int = Field(0, ge=0, description="Passages aux urgences l'année précédente")
    number_inpatient: int = Field(0, ge=0, description="Hospitalisations l'année précédente")
    diag_1: str = Field("414", description="Diagnostic principal (code ICD-9)")
    diag_2: str = Field("411", description="Diagnostic secondaire (code ICD-9)")
    diag_3: str = Field("250", description="Diagnostic additionnel (code ICD-9)")
    number_diagnoses: int = Field(9, ge=1, le=16, description="Nombre de diagnostics")


class Prediction(BaseModel):
    """Réponse renvoyée par /predict."""

    acte_prevu: int
    probabilite_acte: float
    seuil: float
    interpretation: str


def get_model():
    """Charge le modèle sauvegardé, avec une erreur claire s'il est absent."""
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Modèle introuvable ({MODEL_PATH}). Lancer d'abord : python main.py --train",
        )
    return mp.load_model(MODEL_PATH)


@app.get("/")
def accueil():
    """Vérifie que l'API fonctionne."""
    return {"message": "API Acte médical en ligne", "documentation": "/docs"}


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient):
    """Prédit si le patient aura au moins un acte médical pendant son séjour."""
    artifacts = get_model()
    try:
        X = mp.transform_features(pd.DataFrame([patient.model_dump()]))
        pred, proba = mp.predict(artifacts, X)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=f"Donnée invalide : {err}") from err

    acte = int(pred[0])
    return Prediction(
        acte_prevu=acte,
        probabilite_acte=round(float(proba[0]), 3),
        seuil=artifacts["threshold"],
        interpretation=(
            "Acte médical probable : réserver le bloc / le plateau technique"
            if acte
            else "Pas d'acte médical prévu"
        ),
    )


# --- Perspective : réentraînement via l'API ---------------------------------

DATA_PATH = Path("diabetic_data.csv")


class RetrainParams(BaseModel):
    """Hyperparamètres XGBoost (par défaut : les meilleurs trouvés dans le notebook)."""

    n_estimators: int = Field(600, ge=10, le=2000, description="Nombre d'arbres")
    learning_rate: float = Field(0.03, gt=0, le=1, description="Taille de chaque correction")
    max_depth: int = Field(5, ge=1, le=15, description="Profondeur de chaque arbre")
    min_child_weight: float = Field(10, ge=0, description="Patients minimum par feuille")
    subsample: float = Field(0.8, gt=0, le=1, description="Part des patients vue par arbre")
    colsample_bytree: float = Field(0.7, gt=0, le=1, description="Part des variables par arbre")


class RetrainResult(BaseModel):
    """Réponse renvoyée par /retrain."""

    message: str
    hyperparametres: dict
    seuil: float
    metriques: dict
    mlflow_run_id: str


@app.post("/retrain", response_model=RetrainResult)
def retrain(params: RetrainParams):
    """Réentraîne le modèle avec les hyperparamètres envoyés, l'évalue et le sauvegarde."""
    if not DATA_PATH.exists():
        raise HTTPException(status_code=500, detail=f"Données introuvables ({DATA_PATH})")

    X_train, X_test, y_train, y_test = mp.prepare_data(DATA_PATH)
    hyperparametres = {**params.model_dump(), "random_state": 42}
    model = mp.train_model(X_train, y_train, hyperparametres)
    seuil = mp.find_threshold(model, X_train, y_train)
    metriques = mp.evaluate_model(model, X_test, y_test, seuil)
    mp.save_model(model, X_train.columns, seuil, MODEL_PATH)
    run_id = mp.log_run_mlflow(
        model, seuil, metriques, X_test.head(5), artifacts=[MODEL_PATH], run_name="api-retrain"
    )

    return RetrainResult(
        message=f"Modèle réentraîné et sauvegardé dans {MODEL_PATH}",
        hyperparametres=hyperparametres,
        seuil=seuil,
        metriques={nom: round(float(valeur), 3) for nom, valeur in metriques.items()},
        mlflow_run_id=run_id,
    )

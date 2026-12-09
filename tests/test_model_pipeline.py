"""Tests unitaires des fonctions de model_pipeline.py (lancés avec pytest)."""

import pandas as pd

import model_pipeline as mp


def test_famille_diag():
    """Un code connu doit donner la bonne famille de maladies."""
    assert mp.famille_diag("428") == "Circulatoire"
    assert mp.famille_diag("250.83") == "Diabete"
    assert mp.famille_diag("486") == "Respiratoire"
    assert mp.famille_diag("V57") == "Autre"


def test_transform_features():
    """Deux patients doivent devenir un tableau 100 % numérique, sans valeur manquante."""
    patients = pd.DataFrame(
        {
            "race": ["Caucasian", "Asian"],
            "gender": ["Female", "Male"],
            "age": ["[70-80)", "[50-60)"],
            "admission_type_id": [1, 3],
            "admission_source_id": [7, 1],
            "number_outpatient": [0, 2],
            "number_emergency": [1, 0],
            "number_inpatient": [0, 3],
            "diag_1": ["428", "V57"],
            "diag_2": ["250.83", "486"],
            "diag_3": ["401", "820"],
            "number_diagnoses": [9, 5],
        }
    )
    X = mp.transform_features(patients)
    assert len(X) == 2
    assert X.isna().sum().sum() == 0
    assert all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes)
    assert X.loc[0, "age"] == 75
    assert X.loc[1, "admission_type_id_Programmee"] == 1

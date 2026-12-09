"""Point d'entrée : exécute les étapes du pipeline depuis le terminal.

Exemples :
    python main.py --prepare            # préparer les données
    python main.py --train              # entraîner XGBoost, choisir le seuil, sauvegarder
    python main.py --train --tune       # idem, en relançant GridSearchCV (plus long)
    python main.py --evaluate           # recharger model.joblib et l'évaluer sur le test
    python main.py --predict            # prédire pour 5 patients du test
    python main.py --all                # tout enchaîner
"""

import argparse

import model_pipeline as mp


def step_prepare(args):
    """Charge, nettoie, encode et sépare les données."""
    print("=== Préparation des données ===")
    X_train, X_test, y_train, y_test = mp.prepare_data(args.data)
    print(f"Train : {X_train.shape[0]} patients | Test : {X_test.shape[0]} patients")
    print(f"Variables : {X_train.shape[1]}")
    print(f"Patients avec acte -> train : {y_train.mean():.1%} | test : {y_test.mean():.1%}")
    return X_train, X_test, y_train, y_test


def step_train(args, data):
    """Entraîne le modèle, choisit le seuil sur le train et sauvegarde."""
    X_train, _, y_train, _ = data
    print("=== Entraînement de XGBoost ===")
    if args.tune:
        model = mp.tune_model(X_train, y_train)
    else:
        model = mp.train_model(X_train, y_train)
    threshold = mp.find_threshold(model, X_train, y_train)
    print(f"Seuil retenu (meilleure accuracy équilibrée sur le train) : {threshold}")
    mp.save_model(model, X_train.columns, threshold, args.model)


def step_evaluate(args, data):
    """Recharge le modèle et l'évalue sur le test (une seule fois)."""
    _, X_test, _, y_test = data
    print("=== Évaluation sur le test ===")
    artifacts = mp.load_model(args.model)
    X_test = X_test.reindex(columns=artifacts["features"], fill_value=0)
    mp.evaluate_model(artifacts["model"], X_test, y_test, artifacts["threshold"])


def step_predict(args, data):
    """Prédit pour 5 patients du test et compare avec la réalité."""
    _, X_test, _, y_test = data
    print("=== Prédiction (5 patients) ===")
    artifacts = mp.load_model(args.model)
    pred, proba = mp.predict(artifacts, X_test.head(5))
    for p, c, real in zip(proba, pred, y_test.head(5)):
        print(f"proba acte = {p:.2f} -> prédit {c} (réel {real})")


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML : prédiction d'un acte médical")
    parser.add_argument("--prepare", action="store_true", help="préparer les données")
    parser.add_argument("--train", action="store_true", help="entraîner et sauvegarder le modèle")
    parser.add_argument("--tune", action="store_true", help="relancer GridSearchCV pendant --train")
    parser.add_argument("--evaluate", action="store_true", help="évaluer le modèle sauvegardé")
    parser.add_argument("--predict", action="store_true", help="prédire pour quelques patients")
    parser.add_argument("--all", action="store_true", help="exécuter toutes les étapes")
    parser.add_argument("--data", default="diabetic_data.csv", help="chemin du CSV brut")
    parser.add_argument("--model", default="model.joblib", help="chemin du modèle sauvegardé")
    args = parser.parse_args()

    if not any([args.prepare, args.train, args.evaluate, args.predict, args.all]):
        parser.print_help()
        return

    data = step_prepare(args)
    if args.train or args.all:
        step_train(args, data)
    if args.evaluate or args.all:
        step_evaluate(args, data)
    if args.predict or args.all:
        step_predict(args, data)


if __name__ == "__main__":
    main()

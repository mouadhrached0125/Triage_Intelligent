
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


# 1. Chargement des données
DATA_PATH = Path("data/processed/tickets_clean.csv")
df = pd.read_csv(DATA_PATH)

X = df["text"].astype(str)
y = df["priority"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Train:", len(X_train))
print("Test:", len(X_test))


# 2. Pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        min_df=2
    )),
    ("classifier", LinearSVC(
        class_weight="balanced",
        random_state=42
    ))
])


# 3. Hyperparameter grid
param_grid = {
    "tfidf__max_features": [30000, 50000],
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "classifier__C": [0.5, 1, 2, 4]
}


# 4. Grid Search avec Cross-Validation
grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=3,
    n_jobs=2,
    verbose=2
)

print("\nDébut du GridSearchCV...")
grid.fit(X_train, y_train)


# 5. Meilleurs paramètres
print("\nMeilleurs paramètres :")
print(grid.best_params_)

print("\nMeilleur Macro F1 en Cross-Validation :")
print(grid.best_score_)


# 6. Evaluation sur le test set
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")
weighted_f1 = f1_score(y_test, y_pred, average="weighted")

print("\n===== RESULTATS FINAUX =====")
print("Accuracy:", accuracy)
print("Macro F1:", macro_f1)
print("Weighted F1:", weighted_f1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# 7. Sauvegarde du modèle
Path("models").mkdir(exist_ok=True)

joblib.dump(
    best_model,
    "models/LinearSVC_tuned.joblib"
)


# 8. Sauvegarde de la matrice de confusion
Path("reports/figures").mkdir(parents=True, exist_ok=True)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=best_model.classes_
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=best_model.classes_
)

disp.plot(cmap="Blues", values_format="d")
plt.title("LinearSVC Tuned - Confusion Matrix")
plt.tight_layout()
plt.savefig("reports/figures/confusion_LinearSVC_tuned.png")
plt.close()


# 9. Sauvegarde des résultats GridSearch
results = pd.DataFrame(grid.cv_results_)
results.to_csv(
    "reports/linearsvc_tuning_results.csv",
    index=False
)


# 10. Tracking avec MLflow
mlflow.set_experiment("Triage_Intelligent_Priority")

with mlflow.start_run(run_name="LinearSVC_Tuned"):

    mlflow.log_params(grid.best_params_)
    mlflow.log_param("cv", 3)
    mlflow.log_param("scoring", "f1_macro")

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("macro_f1", macro_f1)
    mlflow.log_metric("weighted_f1", weighted_f1)
    mlflow.log_metric("cv_best_macro_f1", grid.best_score_)

    mlflow.sklearn.log_model(
        best_model,
        artifact_path="model"
    )

    mlflow.log_artifact(
        "reports/figures/confusion_LinearSVC_tuned.png"
    )

    mlflow.log_artifact(
        "reports/linearsvc_tuning_results.csv"
    )

print("\nModèle optimisé sauvegardé avec succès !")
print("Fichier: models/LinearSVC_tuned.joblib")

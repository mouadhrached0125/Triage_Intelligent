
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import mlflow

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

# 1. Chargement du dataset
df = pd.read_csv("data/processed/tickets_clean.csv")

X = df["text"].astype(str)
y = df["priority"]

# 2. Même division Train / Test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. Définition des modèles
models = {
    "LogisticRegression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),
    "LinearSVC": LinearSVC(
        class_weight="balanced",
        random_state=42
    ),
    "MultinomialNB": MultinomialNB(alpha=0.5)
}

# 4. Configuration MLflow
mlflow.set_experiment("Triage_Intelligent_Priority")

Path("models").mkdir(exist_ok=True)
Path("reports/figures").mkdir(parents=True, exist_ok=True)

results = []

# 5. Entraînement et comparaison
for name, classifier in models.items():

    print("\n" + "=" * 50)
    print("ENTRAINEMENT :", name)
    print("=" * 50)

    with mlflow.start_run(run_name=name):

        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=50000,
                ngram_range=(1, 2),
                min_df=2,
                stop_words="english"
            )),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(
            y_test, y_pred, average="macro"
        )
        weighted_f1 = f1_score(
            y_test, y_pred, average="weighted"
        )

        print("Accuracy :", round(accuracy, 4))
        print("Macro F1 :", round(macro_f1, 4))
        print("Weighted F1 :", round(weighted_f1, 4))

        print("\nClassification Report :")
        print(classification_report(y_test, y_pred))

        # Enregistrement des paramètres et métriques
        mlflow.log_param("model", name)
        mlflow.log_param("max_features", 50000)
        mlflow.log_param("ngram_range", "(1,2)")
        mlflow.log_param("test_size", 0.20)
        mlflow.log_param("random_state", 42)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("macro_f1", macro_f1)
        mlflow.log_metric("weighted_f1", weighted_f1)

        # Sauvegarde du modèle
        model_path = f"models/{name}.joblib"
        joblib.dump(pipeline, model_path)
        mlflow.log_artifact(model_path)

        # Matrice de confusion
        fig, ax = plt.subplots(figsize=(7, 5))

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            y_pred,
            cmap="Blues",
            ax=ax
        )

        plt.title(f"Confusion Matrix - {name}")
        plt.tight_layout()

        figure_path = f"reports/figures/confusion_{name}.png"
        plt.savefig(figure_path)
        plt.close()

        mlflow.log_artifact(figure_path)

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Macro F1": macro_f1,
            "Weighted F1": weighted_f1
        })

# 6. Tableau comparatif
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="Macro F1",
    ascending=False
)

print("\n\n========== COMPARAISON FINALE ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nRésultats sauvegardés dans reports/model_comparison.csv")
print("Expériences enregistrées avec MLflow.")

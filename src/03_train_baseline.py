
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    ConfusionMatrixDisplay
)

# 1. Chargement des données
df = pd.read_csv("data/processed/tickets_clean.csv")

X = df["text"].astype(str)
y = df["priority"]

# 2. Division Train / Test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Train :", len(X_train))
print("Test :", len(X_test))

# 3. Construction du pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english"
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# 4. Entraînement
print("\nTraining en cours...")
model.fit(X_train, y_train)

# 5. Prédictions
y_pred = model.predict(X_test)

# 6. Évaluation
accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")
weighted_f1 = f1_score(y_test, y_pred, average="weighted")

print("\n========== RÉSULTATS ==========")
print("Accuracy :", round(accuracy, 4))
print("Macro F1 :", round(macro_f1, 4))
print("Weighted F1 :", round(weighted_f1, 4))

print("\nClassification Report :")
print(classification_report(y_test, y_pred))

# 7. Sauvegarde du modèle
Path("models").mkdir(exist_ok=True)
Path("reports/figures").mkdir(parents=True, exist_ok=True)

joblib.dump(model, "models/priority_tfidf_logreg.joblib")

# 8. Matrice de confusion
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    cmap="Blues"
)

plt.title("Confusion Matrix - Priority Classification")
plt.tight_layout()
plt.savefig("reports/figures/confusion_matrix_priority.png")
plt.close()

print("\nModèle sauvegardé dans models/")
print("Matrice sauvegardée dans reports/figures/")

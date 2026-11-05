
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from pathlib import Path

# Charger les données et le modèle
df = pd.read_csv("data/processed/tickets_clean.csv")
model = joblib.load("models/priority_tfidf_logreg.joblib")

X = df["text"].astype(str)
y = df["priority"]

# Reproduire exactement le même split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Prédictions
y_pred = model.predict(X_test)

# Matrice de confusion
labels = ["high", "low", "medium"]
cm = confusion_matrix(y_test, y_pred, labels=labels)

print("MATRICE DE CONFUSION")
print(pd.DataFrame(
    cm,
    index=[f"Réel {x}" for x in labels],
    columns=[f"Prédit {x}" for x in labels]
))

# Sauvegarder la matrice
Path("reports/figures").mkdir(parents=True, exist_ok=True)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - Priority Classification")
plt.tight_layout()
plt.savefig("reports/figures/confusion_matrix_priority.png")
plt.close()

# Examiner quelques erreurs
errors = pd.DataFrame({
    "text": X_test.values,
    "priority_reelle": y_test.values,
    "priority_predite": y_pred
})

errors = errors[
    errors["priority_reelle"] != errors["priority_predite"]
]

print("\nNombre total d'erreurs :", len(errors))
print("\nExemples de tickets mal classifiés :")
print(errors.head(10).to_string(index=False))

errors.head(100).to_csv(
    "reports/priority_errors.csv",
    index=False
)

print("\nErreurs sauvegardées dans reports/priority_errors.csv")

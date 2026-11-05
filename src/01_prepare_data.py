
import pandas as pd
from pathlib import Path

# Chemins
DATA_PATH = Path("data/raw/tickets.csv")
OUTPUT_PATH = Path("data/processed/tickets_clean.csv")

# Chargement
df = pd.read_csv(DATA_PATH)

print("Dimensions initiales :", df.shape)
print("\nColonnes :")
print(df.columns.tolist())

# Garder les tickets en anglais
df = df[df["language"] == "en"].copy()

# Supprimer les lignes sans texte
df = df.dropna(subset=["subject", "body"])

# Supprimer les doublons
df = df.drop_duplicates(subset=["subject", "body"])

# Construire le texte complet
df["text"] = (
    df["subject"].astype(str) + " " +
    df["body"].astype(str)
)

# Vérifier les labels
print("\nRépartition des priorités :")
print(df["priority"].value_counts())

print("\nRépartition des équipes :")
print(df["queue"].value_counts().head(10))

print("\nDimensions après nettoyage :", df.shape)

# Sauvegarde
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("\nDataset nettoyé sauvegardé :", OUTPUT_PATH)


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Chargement
df = pd.read_csv("data/processed/tickets_clean.csv")

print("=" * 50)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 50)

print("\n1. Dimensions :")
print(df.shape)

print("\n2. Informations générales :")
print(df.info())

print("\n3. Valeurs manquantes :")
print(df.isnull().sum())

print("\n4. Répartition des priorités :")
print(df["priority"].value_counts())

print("\n5. Répartition des types :")
print(df["type"].value_counts())

print("\n6. Répartition des équipes :")
print(df["queue"].value_counts())

# Longueur des tickets
df["text_length"] = df["text"].astype(str).apply(len)

print("\n7. Longueur moyenne des tickets :")
print(df["text_length"].mean())

# Dossier des graphiques
Path("reports/figures").mkdir(parents=True, exist_ok=True)

# Graphique 1 : Priorités
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="priority")
plt.title("Distribution des priorités")
plt.xlabel("Priorité")
plt.ylabel("Nombre de tickets")
plt.tight_layout()
plt.savefig("reports/figures/priorities.png")
plt.close()

# Graphique 2 : Types
plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="type",
              order=df["type"].value_counts().index)
plt.title("Distribution des types de tickets")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("reports/figures/types.png")
plt.close()

# Graphique 3 : Top 10 équipes
plt.figure(figsize=(10, 6))
df["queue"].value_counts().head(10).plot(kind="bar")
plt.title("Top 10 des équipes")
plt.xlabel("Équipe")
plt.ylabel("Nombre de tickets")
plt.tight_layout()
plt.savefig("reports/figures/teams.png")
plt.close()

# Graphique 4 : Longueur des tickets
plt.figure(figsize=(8, 5))
sns.histplot(df["text_length"], bins=30, kde=True)
plt.title("Distribution de la longueur des tickets")
plt.xlabel("Nombre de caractères")
plt.tight_layout()
plt.savefig("reports/figures/ticket_length.png")
plt.close()

print("\nEDA terminée !")
print("Graphiques sauvegardés dans reports/figures/")

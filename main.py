# Prévision de la consommation d'électricité en France (données éCO2mix, RTE)
# Objectif : prédire la consommation d'une demi-heure donnée à partir du calendrier
# et de la consommation passée, puis comparer le modèle à la prévision de RTE (J-1).

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

# ===== 1. Chargement des données =====
df = pd.read_csv("data/eco2mix-national-cons-def.csv", sep=";", low_memory=False)
print("Données brutes :", df.shape)

# ===== 2. Nettoyage =====
# Le fichier contient une ligne tous les quarts d'heure, mais la consommation
# réelle n'est renseignée qu'à la demi-heure : on supprime les lignes vides.
df = df.dropna(subset=["Consommation (MW)"])

# ===== 3. Dates =====
df["Date et Heure"] = pd.to_datetime(df["Date et Heure"], utc=True)
df["Date et Heure"] = df["Date et Heure"].dt.tz_convert("Europe/Paris")
df = df.sort_values("Date et Heure").reset_index(drop=True)

# ===== 4. Suppression des doublons =====
# Les doublons correspondent au passage à l'heure d'été (30 lignes au total).
df = df.drop_duplicates(subset=["Date et Heure"])
print("Données nettoyées :", df.shape)

# ===== 5. Variables de calendrier =====
df["heure"] = df["Date et Heure"].dt.hour
df["minute"] = df["Date et Heure"].dt.minute
df["jour_semaine"] = df["Date et Heure"].dt.day_of_week
df["mois"] = df["Date et Heure"].dt.month

# ===== 6. Consommation passée =====
# Recherche par date exacte (et non par décalage de lignes) à cause des petits
# trous du fichier. J-2 et J-7 : à la veille, la consommation de la veille
# n'est pas encore connue, comme pour la prévision de RTE.
serie = df.set_index("Date et Heure")["Consommation (MW)"]
df["conso_j2"] = (df["Date et Heure"] - pd.Timedelta(days=2)).map(serie)
df["conso_j7"] = (df["Date et Heure"] - pd.Timedelta(days=7)).map(serie)
df = df.dropna(subset=["conso_j2", "conso_j7"])

# ===== 7. Séparation entraînement / test (par date) =====
coupure = pd.Timestamp("2024-01-01", tz="Europe/Paris")
train = df[df["Date et Heure"] < coupure]
test = df[df["Date et Heure"] >= coupure]
variables = ["heure", "minute", "jour_semaine", "mois", "conso_j2", "conso_j7"]
X_train = train[variables]
y_train = train["Consommation (MW)"]
X_test = test[variables]
y_test = test["Consommation (MW)"]
print("Entraînement :", len(train), "lignes | Test :", len(test), "lignes")

# ===== 8. Modèles =====
modele_lineaire = LinearRegression()
modele_lineaire.fit(X_train, y_train)
pred_lineaire = modele_lineaire.predict(X_test)

modele_boosting = HistGradientBoostingRegressor(random_state=0)
modele_boosting.fit(X_train, y_train)
pred_boosting = modele_boosting.predict(X_test)

# ===== 9. Évaluation =====
def afficher(nom, prediction):
    mae = mean_absolute_error(y_test, prediction)
    mape = mean_absolute_percentage_error(y_test, prediction) * 100
    print(f"{nom} : erreur moyenne = {mae:.0f} MW ({mape:.2f} %)")

afficher("Régression linéaire", pred_lineaire)
afficher("Gradient boosting", pred_boosting)
afficher("Prévision RTE (J-1)", test["Prévision J-1 (MW)"])

# ===== 10. Erreur par mois =====
resultats = test[["Date et Heure", "Consommation (MW)", "Prévision J-1 (MW)"]].copy()
resultats["Prévision modèle (MW)"] = pred_boosting
resultats["erreur"] = (resultats["Consommation (MW)"] - resultats["Prévision modèle (MW)"]).abs()
resultats["mois"] = resultats["Date et Heure"].dt.month
print(resultats.groupby("mois")["erreur"].mean())

# ===== 11. Graphique et export =====
debut = pd.Timestamp("2024-01-08", tz="Europe/Paris")
fin = pd.Timestamp("2024-01-15", tz="Europe/Paris")
semaine = resultats[(resultats["Date et Heure"] >= debut) & (resultats["Date et Heure"] < fin)]

plt.figure(figsize=(12, 5))
plt.plot(semaine["Date et Heure"], semaine["Consommation (MW)"], label="Réel")
plt.plot(semaine["Date et Heure"], semaine["Prévision modèle (MW)"], label="Mon modèle")
plt.plot(semaine["Date et Heure"], semaine["Prévision J-1 (MW)"], label="RTE (J-1)")
plt.ylabel("MW")
plt.title("Consommation d'électricité : une semaine de janvier 2024")
plt.legend()
plt.savefig("graphique.png")
resultats.to_csv("data/resultats_test.csv", index=False)
print("Graphique et résultats enregistrés.")
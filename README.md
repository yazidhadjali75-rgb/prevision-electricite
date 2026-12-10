# Prévision de la consommation d'électricité en France

Projet de machine learning : prédire la consommation nationale d'électricité (au pas d'une demi-heure) et comparer le résultat à la prévision officielle de RTE.

**En bref :** le gradient boosting réduit l'erreur d'environ 20 % par rapport à la régression linéaire (4,09 % contre 5,16 %), mais reste au-dessus de la prévision RTE (2,73 %), qui s'appuie sur des prévisions météo que mon modèle n'utilise pas.

## Données
- Source : [éCO2mix nationales consolidées et définitives (RTE) sur data.gouv.fr](https://www.data.gouv.fr/datasets/donnees-eco2mix-nationales-consolidees-et-definitives)
- Période : janvier 2012 à août 2026, 257 105 lignes après nettoyage.
- Le fichier (environ 82 Mo) n'est pas dans le dépôt : à télécharger et à placer dans `data/` sous le nom `eco2mix-national-cons-def.csv`.

## Méthode
1. **Nettoyage** : suppression des lignes sans consommation (le fichier a une ligne par quart d'heure, mais la mesure n'existe qu'à la demi-heure) et de 30 doublons dus au passage à l'heure d'été.
2. **Dates** converties en heure de Paris et triées dans l'ordre chronologique.
3. **Variables** : heure, minute, jour de la semaine, mois, consommation d'il y a 2 jours (J-2) et d'il y a 7 jours (J-7). J-2 et non J-1 : RTE établit sa prévision la veille, quand la consommation de la veille au soir n'est pas encore connue.
4. **Découpage par date** : les lignes pour lesquelles J-2 ou J-7 n'existent pas (début de la série) sont supprimées, puis les données sont séparées : entraînement de 2012 à 2023 (209 976 lignes), test de 2024 à août 2026 (46 735 lignes).
5. **Modèles** (scikit-learn) : régression linéaire (référence) et gradient boosting.
6. **Évaluation** : erreur absolue moyenne, en MW et en %.

## Résultats (période de test)

| Modèle | Erreur moyenne | En % |
|---|---|---|
| Régression linéaire | 2 635 MW | 5,16 % |
| Gradient boosting | 2 135 MW | 4,09 % |
| Prévision RTE (J-1) | 1 364 MW | 2,73 % |

La comparaison avec RTE est à nuancer : RTE dispose de prévisions météo, pas mon modèle.

L'erreur du gradient boosting est 3 à 4 fois plus grande en hiver (janvier : 4 194 MW) qu'en été (septembre : 962 MW).

![Consommation réelle, modèle et RTE](graphique.png)

## Limites
- Le modèle ne connaît pas la météo, ni les jours fériés et les vacances.
- Sur la semaine du 8 janvier 2024, il sous-estime fortement en début de semaine. Hypothèse : ses variables J-2 et J-7 pointent alors sur des jours de congés ou de week-end. À vérifier avec les jours fériés et la météo.

## Pistes d'amélioration
- Ajouter la température (en tenant compte du fait qu'une température observée avantage le modèle par rapport à RTE, qui utilise des prévisions).
- Ajouter les jours fériés.

## Reproduire
1. Télécharger le fichier éCO2mix (lien ci-dessus) et le placer dans `data/` sous le nom `eco2mix-national-cons-def.csv`.
2. Installer les dépendances et lancer le script :
```
pip install -r requirements.txt
python main.py
```
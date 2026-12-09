"""Gradient boosting sur histogrammes, avec un modèle par cible.

Les arbres n’ont pas besoin de variables standardisées. L’expert est encodé
en one-hot, ce qui permet aux arbres de séparer les styles quand c’est utile.
L’arrêt anticipé interne est désactivé : sa validation tirerait des lignes au
hasard sans garder ensemble les cinq retouches d’une photo. Le nombre
d’itérations se règle donc avec la grille.
"""

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline

from ..outils_sklearn import preprocesseur

NOM = "Boosting"

# Grille de départ, celle de l’étape 1 du notebook d’entraînement. Une
# combinaison prend de quelques secondes à une minute.
GRILLE = {
    "learning_rate": [0.05, 0.1],
    "max_iter": [200, 400],
    "max_leaf_nodes": [15, 31],
    "min_samples_leaf": [20],
    "l2_regularization": [0.0],
}

# Réglage retenu après les trois étapes du notebook d’entraînement (validation
# croisée à 5 plis groupée par photo, sur le train set seulement) :
# 1. grille de départ : meilleur point `learning_rate=0.05`, `max_iter=400`,
#    `max_leaf_nodes=31` (R² moyen 0,528) ;
# 2. forme des arbres autour de ce point : `min_samples_leaf=50` gagne 0,005,
#    `l2_regularization=10` ne change presque pas le score mais réduit l’écart
#    entre plis ;
# 3. courbes du R² selon le nombre d’itérations pour plusieurs taux, puis
#    grille de confirmation : plateau à `learning_rate=0.03` entre 1 000 et
#    1 200 itérations (R² moyen 0,536). On garde 1 000, plus rapide à score égal.
MEILLEURS_PARAMETRES = {
    "learning_rate": 0.03,
    "max_iter": 1000,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 50,
    "l2_regularization": 10.0,
}


def creer_modele(entrees, learning_rate=0.1, max_iter=200, max_leaf_nodes=31,
                 min_samples_leaf=20, l2_regularization=0.0, graine=0):
    boosting = HistGradientBoostingRegressor(
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        early_stopping=False,
        random_state=graine,
    )
    return Pipeline([
        ("preparation", preprocesseur(entrees, standardiser=False)),
        ("boosting", MultiOutputRegressor(boosting)),
    ])

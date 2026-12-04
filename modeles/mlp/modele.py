"""Perceptron multicouche qui prédit les trois écarts en même temps.

Les entrées et les cibles sont standardisées : sans cela, `delta_chroma`,
exprimé en unités C*, dominerait l’erreur des deux autres cibles. L’arrêt
anticipé garde 10 % du jeu d’entraînement de chaque appel. Ces lignes sont
tirées au hasard, sans grouper les retouches d’une photo : l’arrêt peut être
un peu tardif, mais le test réservé n’est pas touché.
"""

from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..outils_sklearn import preprocesseur

NOM = "MLP"

# Grille de départ. Les couches sont données du côté entrée vers la sortie.
GRILLE = {
    "couches": [(64,), (128, 64)],
    "alpha": [1e-4, 1e-3, 1e-2],
    "learning_rate_init": [1e-3],
}


def creer_modele(entrees, couches=(128, 64), alpha=1e-3, learning_rate_init=1e-3,
                 max_iter=500, graine=0):
    reseau = MLPRegressor(
        hidden_layer_sizes=tuple(couches),
        alpha=alpha,
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=graine,
    )
    return TransformedTargetRegressor(
        regressor=Pipeline([("preparation", preprocesseur(entrees)), ("mlp", reseau)]),
        transformer=StandardScaler(),
    )

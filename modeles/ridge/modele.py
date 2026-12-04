"""Régression Ridge multi-sortie sur les mesures de la photo et l’expert.

Le modèle est linéaire dans ses entrées. Avec `degre=2`, il ajoute les carrés
et les produits deux à deux des mesures standardisées, ce qui permet par
exemple de corriger davantage une photo à la fois sombre et peu contrastée.
"""

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from ..outils_sklearn import preprocesseur

NOM = "Ridge"

# Grille de départ. À élargir ou resserrer selon les résultats.
GRILLE = {
    "alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
    "degre": [1, 2],
}


def creer_modele(entrees, alpha=1.0, degre=1):
    if degre == 1:
        mesures = StandardScaler()
    else:
        mesures = Pipeline([
            ("standardisation", StandardScaler()),
            ("polynome", PolynomialFeatures(degree=degre, include_bias=False)),
        ])
    return Pipeline([
        ("preparation", preprocesseur(entrees, mesures=mesures)),
        ("ridge", Ridge(alpha=alpha)),
    ])

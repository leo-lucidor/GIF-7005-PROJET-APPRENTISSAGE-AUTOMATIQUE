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

# Grille retenue après exploration de `alpha` de 1e-3 à 1e6 par décade, puis
# affinage entre 200 et 5 000. Le meilleur réglage est `alpha=2000` avec
# `degre=2` (R² moyen 0,457 en validation croisée à 5 plis sur le train set),
# sur un plateau de 1 500 à 3 000 plus large que l’écart-type entre plis.
# À `degre=1`, le R² moyen est plat de 0,001 à 100 et plafonne à 0,421 :
# les interactions entre mesures apportent surtout du R² sur `delta_chroma`.
GRILLE = {
    "alpha": [10.0, 100.0, 500.0, 1000.0, 2000.0, 5000.0, 20000.0],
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

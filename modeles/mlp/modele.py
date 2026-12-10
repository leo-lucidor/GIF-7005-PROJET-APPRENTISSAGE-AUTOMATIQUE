"""Perceptron multicouche qui prédit les trois écarts en même temps.

Les entrées et les cibles sont standardisées : sans cela, `delta_chroma`,
exprimé en unités C*, dominerait l’erreur des deux autres cibles.

L’arrêt anticipé de scikit-learn est désactivé : sa validation interne tire
10 % des lignes au hasard, si bien que les cinq retouches d’une photo se
retrouvent des deux côtés et que le score de validation est optimiste. Le
nombre d’époques `max_iter` se règle donc comme les autres hyperparamètres,
par validation croisée groupée par photo, à l’aide de `courbes_epoques`.
L’arrêt sur la perte d’entraînement est désactivé lui aussi : il coupait
l’apprentissage bien avant `max_iter`, qui ne réglait alors plus rien.
"""

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..fivek_evaluation import CIBLES, plis_par_photo
from ..outils_sklearn import preprocesseur, tableau_entrees

NOM = "MLP"

# Grille de départ, celle du premier tour du notebook d’entraînement : forme du
# réseau et régularisation, avec un taux d’apprentissage fixe. Le nombre
# d’époques de chaque combinaison est lu sur sa courbe de validation.
GRILLE = {
    "couches": [(16,), (32,), (64,), (128,), (32, 16), (64, 32), (128, 64)],
    "alpha": [0.1, 0.3, 1.0, 3.0, 10.0],
    "learning_rate_init": [1e-3],
}

# Réglage retenu après les trois tours du notebook d’entraînement (validation
# croisée à 5 plis groupée par photo, sur le train set seulement), commentés
# dans le notebook :
# 1. forme et régularisation : `alpha=3` est le meilleur pour six réseaux sur
#    sept ; les cinq premières formes se tiennent en 0,002 de R² moyen ;
# 2. taux et époques sur les deux meilleures formes : plus le taux est bas,
#    mieux c’est, avec un plateau entre 3e-4 et 1e-4 ;
# 3. confirmation avec `fit` : R² moyen 0,5138 à 225 époques, équivalent à
#    450 époques (0,5140). On garde 225, deux fois plus rapide.
MEILLEURS_PARAMETRES = {
    "alpha": 3.0,
    "couches": (128, 64),
    "learning_rate_init": 1e-4,
    "max_iter": 225,
}


def _reseau(couches, alpha, learning_rate_init, max_iter, graine):
    return MLPRegressor(
        hidden_layer_sizes=tuple(couches),
        alpha=alpha,
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        early_stopping=False,
        # Sans arrêt sur la perte d’entraînement : le réseau fait exactement
        # `max_iter` époques, comme sur les courbes de validation.
        n_iter_no_change=max_iter,
        random_state=graine,
    )


def creer_modele(entrees, couches=(32,), alpha=1.0, learning_rate_init=1e-3,
                 max_iter=200, graine=0):
    return TransformedTargetRegressor(
        regressor=Pipeline([
            ("preparation", preprocesseur(entrees)),
            ("mlp", _reseau(couches, alpha, learning_rate_init, max_iter, graine)),
        ]),
        transformer=StandardScaler(),
    )


def courbes_epoques(parametres, train, entrees, n_plis=5, graine=0, n_epoques=300, pas=10):
    """R² de validation selon le nombre d’époques, pour chaque pli groupé par photo.

    Le réseau apprend une époque à la fois (`partial_fit`) sur les photos
    d’apprentissage du pli. Tous les `pas` époques, il est évalué sur les photos
    de validation du pli, qu’il n’a jamais vues. Le générateur aléatoire est
    partagé entre les époques, comme dans `fit`, mais `fit` remélange la
    permutation de l’époque précédente : les lots diffèrent, et le point de la
    courbe à `max_iter` époques s’écarte du score de `fit` d’environ 0,002,
    l’ordre de la variation d’une graine à l’autre.
    Renvoie un tableau (pli, epoque, cible, R²) et les pertes d’entraînement.
    """
    parametres = {k: v for k, v in parametres.items() if k != "max_iter"}
    graine_reseau = parametres.pop("graine", 0)
    lignes, pertes = [], {}
    for pli, (masque_app, masque_val) in enumerate(plis_par_photo(train, n_plis, graine), start=1):
        apprentissage, validation = train.loc[masque_app], train.loc[masque_val]
        preparation = preprocesseur(entrees).fit(tableau_entrees(apprentissage, entrees))
        echelle = StandardScaler().fit(apprentissage[CIBLES])
        X_app = preparation.transform(tableau_entrees(apprentissage, entrees))
        X_val = preparation.transform(tableau_entrees(validation, entrees))
        y_app = echelle.transform(apprentissage[CIBLES])
        y_val = echelle.transform(validation[CIBLES])
        # `partial_fit` recrée son générateur à partir d’une graine entière à
        # chaque appel et mélangerait les lots dans le même ordre à chaque époque.
        reseau = _reseau(max_iter=1, graine=np.random.RandomState(graine_reseau), **parametres)
        for epoque in range(1, n_epoques + 1):
            reseau.partial_fit(X_app, y_app)
            if epoque % pas == 0:
                erreur = reseau.predict(X_val) - y_val
                # Le R² ne dépend pas de la standardisation de chaque cible.
                r2 = 1 - (erreur ** 2).sum(axis=0) / ((y_val - y_val.mean(axis=0)) ** 2).sum(axis=0)
                lignes += [(pli, epoque, cible, valeur) for cible, valeur in zip(CIBLES, r2)]
        pertes[pli] = reseau.loss_curve_
    courbes = pd.DataFrame(lignes, columns=["pli", "epoque", "cible", "R²"])
    return courbes, pd.DataFrame(pertes, index=pd.RangeIndex(1, n_epoques + 1, name="epoque"))


def sommet(courbes, fenetre=5):
    """Meilleure époque et R² moyen (trois cibles, cinq plis) de la courbe lissée.

    Une fois le réseau convergé, le R² de validation oscille d’environ ±0,003
    d’un point à l’autre, car Adam garde un taux d’apprentissage constant. Les
    plis partagent la graine et la taille d’échantillon : leurs oscillations
    sont en phase et ne se compensent pas dans la moyenne. Le maximum brut
    retiendrait donc un pic de bruit. La moyenne glissante sur `fenetre` points
    donne une époque stable et un R² qui n’est pas gonflé par ce pic.
    """
    moyenne = courbes.groupby("epoque")["R²"].mean()
    lissee = moyenne.rolling(fenetre, center=True, min_periods=1).mean()
    return int(lissee.idxmax()), float(lissee.max())

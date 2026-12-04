"""Outils communs aux modèles scikit-learn : entrées, variantes, réglage et analyses.

Les trois méthodes (Ridge, Boosting, MLP) fournissent une fonction
`creer_modele(entrees, **hyperparametres)`. Les fonctions de ce module
s’occupent du reste avec les mêmes règles pour tout le monde :

- partitions groupées par photo, sur le train set uniquement ;
- trois variantes comparées avec les mêmes hyperparamètres ;
- prédictions du test calculées par un modèle qui n’a vu que le train set ;
- fiche du ZIP au format attendu par `catalogue.publier_modele`.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .fivek_evaluation import (
    CIBLES,
    EXPERTS,
    IDENTIFIANTS,
    evaluer_predictions,
    metriques,
    plis_par_photo,
)

PREFIXES_ONEFORMER = ("nb_", "pourcentage_")
COLONNES_PREDITES = [f"pred_{cible}" for cible in CIBLES]


# ---------------------------------------------------------------- Entrées
def entrees_sans_oneformer(entrees):
    """Retire les 20 variables OneFormer de la liste des entrées."""
    return [nom for nom in entrees if not nom.startswith(PREFIXES_ONEFORMER)]


def tableau_entrees(donnees, entrees):
    """Tableau fourni aux modèles : `expert`, puis les entrées dans l’ordre de la fiche."""
    return donnees[["expert", *entrees]]


def encodeur_expert():
    """Encodage one-hot de l’expert. Un expert inconnu ou absent donne une ligne de zéros."""
    return OneHotEncoder(categories=[EXPERTS], handle_unknown="ignore", sparse_output=False)


def preprocesseur(entrees, standardiser=True, mesures=None):
    """Prépare `expert` et les mesures de la photo.

    `mesures` remplace la transformation des mesures, par exemple un pipeline
    qui standardise puis ajoute des termes polynomiaux.
    """
    if mesures is None:
        mesures = StandardScaler() if standardiser else "passthrough"
    return ColumnTransformer(
        [("expert", encodeur_expert(), ["expert"]), ("mesures", mesures, list(entrees))],
        verbose_feature_names_out=False,
    )


class ParExpert(RegressorMixin, BaseEstimator):
    """Entraîne une copie de `estimateur` par expert et oriente chaque ligne vers la sienne."""

    def __init__(self, estimateur):
        self.estimateur = estimateur

    def fit(self, X, y):
        experts = X["expert"].astype(str).to_numpy()
        y = np.asarray(y, dtype=float)
        self.modeles_ = {
            expert: clone(self.estimateur).fit(X.loc[experts == expert], y[experts == expert])
            for expert in np.unique(experts)
        }
        return self

    def predict(self, X):
        experts = X["expert"].astype(str).to_numpy()
        inconnus = sorted(set(experts) - set(self.modeles_))
        if inconnus:
            raise ValueError(f"Aucun modèle entraîné pour les experts {inconnus}.")
        sortie = None
        for expert in np.unique(experts):
            masque = experts == expert
            predit = np.asarray(self.modeles_[expert].predict(X.loc[masque]), dtype=float)
            if sortie is None:
                sortie = np.empty((len(X), *predit.shape[1:]))
            sortie[masque] = predit
        return sortie


def variantes(entrees):
    """Les trois variantes comparées par chaque méthode."""
    return {
        "Commun · 60 variables": {"entrees": list(entrees), "par_expert": False},
        "Commun · sans OneFormer": {"entrees": entrees_sans_oneformer(entrees), "par_expert": False},
        "Un modèle par expert · 60 variables": {"entrees": list(entrees), "par_expert": True},
    }


def construire(fabrique, entrees, parametres, par_expert=False):
    """Crée le modèle non entraîné décrit par une variante et des hyperparamètres."""
    modele = fabrique(list(entrees), **parametres)
    return ParExpert(modele) if par_expert else modele


# ---------------------------------------------------------------- Entraînement et scores
def predire(modele, apprentissage, evaluation, entrees):
    """Entraîne une copie du modèle et renvoie les prédictions au format du ZIP."""
    modele = clone(modele).fit(tableau_entrees(apprentissage, entrees), apprentissage[CIBLES])
    predictions = evaluation[IDENTIFIANTS].copy()
    predit = np.asarray(modele.predict(tableau_entrees(evaluation, entrees)), dtype=float)
    predictions[COLONNES_PREDITES] = predit.reshape(len(evaluation), len(CIBLES))
    return predictions, modele


def validation_croisee(modele, train, entrees, n_plis=5, graine=0):
    """Scores par pli et par cible, au format de `validation-croisee.csv`."""
    scores = {}
    for pli, (masque_apprentissage, masque_validation) in enumerate(
        plis_par_photo(train, n_plis, graine), start=1,
    ):
        validation = train.loc[masque_validation]
        predictions, _ = predire(modele, train.loc[masque_apprentissage], validation, entrees)
        scores[pli] = evaluer_predictions(validation, predictions).metriques
    return pd.concat(scores, names=["pli", "cible"]).reset_index()


def resumer(scores):
    """R² moyen sur les plis pour chaque cible, et leur moyenne."""
    r2 = scores.groupby("cible")["R²"].mean().reindex(CIBLES)
    resume = {f"R² {cible}": r2[cible] for cible in CIBLES}
    resume["R² moyen"] = r2.mean()
    resume["écart-type R² moyen"] = scores.groupby("pli")["R²"].mean().std()
    return resume


def rechercher_hyperparametres(fabrique, grille, train, entrees, n_plis=5, graine=0):
    """Évalue chaque combinaison de la grille par validation croisée groupée par photo.

    Le tableau est trié du meilleur au moins bon R² moyen. La colonne
    `parametres` contient le dictionnaire à passer à `creer_modele`.
    """
    combinaisons = list(ParameterGrid(grille))
    lignes = []
    for numero, parametres in enumerate(combinaisons, start=1):
        debut = perf_counter()
        scores = validation_croisee(construire(fabrique, entrees, parametres), train, entrees, n_plis, graine)
        resume = resumer(scores)
        lignes.append({**parametres, **resume, "durée (s)": perf_counter() - debut, "parametres": parametres})
        print(
            f"{numero}/{len(combinaisons)} · R² moyen {resume['R² moyen']:.4f} · "
            f"{perf_counter() - debut:.0f} s · {parametres}",
            flush=True,
        )
    return pd.DataFrame(lignes).sort_values("R² moyen", ascending=False, ignore_index=True)


def comparer_variantes(fabrique, parametres, train, configurations, n_plis=5, graine=0):
    """Compare les variantes avec les mêmes hyperparamètres et les mêmes plis.

    Renvoie le tableau trié et les scores par pli de chaque variante.
    """
    scores_par_variante, lignes = {}, {}
    for nom, configuration in configurations.items():
        debut = perf_counter()
        modele = construire(fabrique, configuration["entrees"], parametres, configuration["par_expert"])
        scores = validation_croisee(modele, train, configuration["entrees"], n_plis, graine)
        scores_par_variante[nom] = scores
        lignes[nom] = {**resumer(scores), "durée (s)": perf_counter() - debut}
        print(f"{nom} · R² moyen {lignes[nom]['R² moyen']:.4f}", flush=True)
    tableau = pd.DataFrame(lignes).T.sort_values("R² moyen", ascending=False)
    tableau.index.name = "variante"
    return tableau, scores_par_variante


# ---------------------------------------------------------------- Fiche
def _valeur_json(valeur):
    if isinstance(valeur, (tuple, list)):
        return [_valeur_json(element) for element in valeur]
    if isinstance(valeur, np.generic):
        return valeur.item()
    return valeur


def fiche_modele(nom, chemin_csv, donnees, train, test, *, entrees, parametres, par_expert,
                 variante, graine, part_test, n_plis):
    """Fiche du ZIP : celle de la Moyenne, plus de quoi reconstruire le modèle."""
    return {
        "nom": nom,
        "entrainement": {
            "dataset": Path(chemin_csv).name,
            "lignes": int(len(donnees)),
            "photos": int(donnees["photo_id"].nunique()),
        },
        "entrees": list(entrees),
        "cibles": CIBLES,
        "experts": sorted(donnees["expert"].unique()),
        "variante": variante,
        "par_expert": bool(par_expert),
        "hyperparametres": {cle: _valeur_json(valeur) for cle, valeur in parametres.items()},
        "evaluation": {
            "sha256_dataset": sha256(Path(chemin_csv).read_bytes()).hexdigest(),
            "graine": graine,
            "part_test": part_test,
            "n_plis": n_plis,
            "photos_entrainement": int(train["photo_id"].nunique()),
            "photos_test": int(test["photo_id"].nunique()),
        },
    }


def reconstruire_depuis_fiche(fabrique, fiche):
    """Modèle non entraîné avec la variante et les hyperparamètres de la fiche."""
    return construire(fabrique, fiche["entrees"], fiche["hyperparametres"], fiche["par_expert"])


# ---------------------------------------------------------------- Analyses
def metriques_par_tranche(resultat, donnees_test, colonne="luminosite_base", n_tranches=3):
    """Métriques du test pour des tranches de même effectif d’une mesure de départ."""
    table = resultat.predictions.merge(
        donnees_test[IDENTIFIANTS + [colonne]], on=IDENTIFIANTS, validate="one_to_one",
    )
    tables = {}
    for intervalle, groupe in table.groupby(pd.qcut(table[colonne], n_tranches), observed=True):
        nom = f"{intervalle.left:.2f} à {intervalle.right:.2f} ({len(groupe)} paires)".replace(".", ",")
        tables[nom] = metriques(groupe[CIBLES].to_numpy(), groupe[COLONNES_PREDITES].to_numpy(), CIBLES)
    return pd.concat(tables, names=[f"tranche de {colonne}"])


def importance_permutation(modele, donnees, entrees, n_repetitions=3, graine=0):
    """Baisse du R² de chaque cible quand une colonne d’entrée est mélangée.

    À calculer sur le test avec un modèle entraîné sur le train set seulement.
    """
    scoring = {
        cible: (lambda indice: lambda estimateur, X, y: r2_score(
            np.asarray(y)[:, indice], np.asarray(estimateur.predict(X))[:, indice],
        ))(indice)
        for indice, cible in enumerate(CIBLES)
    }
    X = tableau_entrees(donnees, entrees)
    resultat = permutation_importance(
        modele, X, donnees[CIBLES].to_numpy(), scoring=scoring,
        n_repeats=n_repetitions, random_state=graine,
    )
    table = pd.DataFrame(
        {cible: resultat[cible].importances_mean for cible in CIBLES}, index=X.columns,
    )
    table.index.name = "variable"
    table["moyenne"] = table[CIBLES].mean(axis=1)
    return table.sort_values("moyenne", ascending=False)

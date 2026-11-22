"""Modèles de prédiction des trois écarts de retouche du FiveK.

Chaque modèle suit la même interface pour être évalué par `fivek_evaluation.py`
et par l’interface `app_test_dataset.py`.

- `fit(X, y)` reçoit un DataFrame `X` avec la colonne `expert` et les entrées du
  schéma JSON, et un DataFrame `y` avec les trois colonnes cibles.
- `predict(X)` renvoie un tableau NumPy de forme `(n_lignes, n_cibles)` dans
  l’ordre des colonnes de `y`.

Pour ajouter un modèle, écrire une classe qui hérite de `ModeleFiveK` et
l’enregistrer dans `MODELES`. Elle apparaîtra automatiquement dans l’interface.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


MESURES_GLOBALES = ["luminosite_base", "contraste_base", "chroma_base"]


class ModeleFiveK:
    nom = "Modèle"
    description = ""

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "ModeleFiveK":
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class ModeleMoyenne(ModeleFiveK):
    """Prédit pour chaque cible la moyenne observée à l’entraînement."""

    nom = "Moyenne globale"
    description = "Prédit la moyenne d’entraînement de chaque cible, quelle que soit la photo."

    def fit(self, X, y):
        self.moyennes_ = y.mean().to_numpy(dtype=float)
        return self

    def predict(self, X):
        return np.tile(self.moyennes_, (len(X), 1))


class ModeleMoyenneParExpert(ModeleFiveK):
    """Prédit la moyenne d’entraînement de chaque cible pour l’expert de la ligne."""

    nom = "Moyenne par expert"
    description = "Prédit la moyenne d’entraînement de chaque cible pour l’expert A à E de la ligne."

    def fit(self, X, y):
        self.moyennes_ = y.mean().to_numpy(dtype=float)
        self.par_expert_ = y.groupby(X["expert"].to_numpy()).mean()
        return self

    def predict(self, X):
        table = self.par_expert_.reindex(X["expert"].to_numpy())
        valeurs = table.to_numpy(dtype=float)
        # Un expert absent de l’entraînement reçoit la moyenne globale.
        manquants = np.isnan(valeurs)
        valeurs[manquants] = np.broadcast_to(self.moyennes_, valeurs.shape)[manquants]
        return valeurs


class ModeleLineaire(ModeleFiveK):
    """Régression ridge sur des entrées standardisées, avec l’expert encodé en one-hot."""

    def __init__(self, colonnes=None, nom=None, description=None, alpha=1.0):
        self.colonnes = colonnes
        self.alpha = alpha
        if nom:
            self.nom = nom
        if description:
            self.description = description

    def _matrice(self, X):
        numeriques = X[self.colonnes_].to_numpy(dtype=float)
        experts = (X["expert"].to_numpy()[:, None] == self.experts_[None, :]).astype(float)
        return np.hstack([(numeriques - self.centre_) / self.echelle_, experts])

    def fit(self, X, y):
        from sklearn.linear_model import Ridge

        entrees = [c for c in X.columns if c != "expert"]
        self.colonnes_ = list(self.colonnes) if self.colonnes else entrees
        self.experts_ = np.array(sorted(X["expert"].unique()))
        numeriques = X[self.colonnes_].to_numpy(dtype=float)
        self.centre_ = numeriques.mean(axis=0)
        self.echelle_ = numeriques.std(axis=0)
        self.echelle_[self.echelle_ == 0] = 1.0
        self.modele_ = Ridge(alpha=self.alpha).fit(self._matrice(X), y.to_numpy(dtype=float))
        return self

    def predict(self, X):
        return self.modele_.predict(self._matrice(X))


MODELES = {
    "Moyenne globale": ModeleMoyenne,
    "Moyenne par expert": ModeleMoyenneParExpert,
    "Ridge · 3 mesures globales + expert": lambda: ModeleLineaire(
        colonnes=MESURES_GLOBALES,
        nom="Ridge · 3 mesures globales + expert",
        description="Régression linéaire régularisée sur luminosité, contraste et chroma de base, plus l’expert.",
    ),
    "Ridge · toutes les entrées + expert": lambda: ModeleLineaire(
        nom="Ridge · toutes les entrées + expert",
        description="Régression linéaire régularisée sur les 60 entrées du schéma, plus l’expert.",
    ),
}


def creer_modele(nom: str) -> ModeleFiveK:
    return MODELES[nom]()

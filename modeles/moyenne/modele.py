"""Modèles de référence basés sur les moyennes d’entraînement."""

import numpy as np


class ModeleMoyenne:
    """Prédit pour chaque cible la moyenne observée à l’entraînement."""

    nom = "Moyenne globale"
    utilise_expert = False

    def fit(self, X, y):
        self.moyennes_ = y.mean().to_numpy(dtype=float)
        return self

    def predict(self, X):
        return np.tile(self.moyennes_, (len(X), 1))


class ModeleMoyenneParExpert:
    """Prédit la moyenne d’entraînement de chaque cible pour l’expert de la ligne."""

    nom = "Moyenne par expert"
    utilise_expert = True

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

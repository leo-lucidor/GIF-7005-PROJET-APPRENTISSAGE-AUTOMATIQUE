"""Lecture et publication des modèles entraînés livrés à l’interface."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import numpy as np
import pandas as pd

from . import DOSSIER_MODELES
from .fivek_evaluation import CIBLES, EXPERTS, IDENTIFIANTS


def verifier_fiche(fiche):
    """Vérifie les données nécessaires au chargement et à la prédiction."""
    if not isinstance(fiche, dict) or not isinstance(fiche.get("nom"), str) or not fiche["nom"].strip():
        raise ValueError("La fiche doit donner un nom au modèle.")
    if fiche.get("cibles") != CIBLES:
        raise ValueError(f"Le modèle doit prédire les cibles dans cet ordre {CIBLES}.")
    for cle in ("entrees", "experts"):
        valeurs = fiche.get(cle)
        if (
            not isinstance(valeurs, list)
            or any(not isinstance(valeur, str) or not valeur.strip() for valeur in valeurs)
            or len(valeurs) != len(set(valeurs))
        ):
            raise ValueError(f"La fiche doit contenir une liste sans doublons pour {cle}.")
    if set(fiche["entrees"]) & set(IDENTIFIANTS + CIBLES):
        raise ValueError("Déclarer les identifiants et les cibles dans leurs champs dédiés.")
    if set(fiche["experts"]) - set(EXPERTS):
        raise ValueError(f"Les experts du modèle doivent appartenir à {EXPERTS}.")

    entrainement = fiche.get("entrainement")
    if (
        not isinstance(entrainement, dict)
        or not isinstance(entrainement.get("dataset"), str)
        or not entrainement["dataset"].strip()
        or any(type(entrainement.get(cle)) is not int or entrainement[cle] < 1
               for cle in ("lignes", "photos"))
    ):
        raise ValueError("Indiquer le dataset d’entraînement et ses nombres de paires et de photos.")

    if "oneformer" not in fiche:
        return
    scene = fiche["oneformer"]
    if (
        not isinstance(scene, dict)
        or not isinstance(scene.get("categories"), list)
        or not isinstance(scene.get("medianes"), dict)
        or not isinstance(scene.get("seuil"), (int, float))
        or not 0 <= scene["seuil"] < 1
    ):
        raise ValueError("Pour OneFormer, fournir les catégories, les médianes et un seuil entre 0 et 1 exclu.")
    for categorie in scene["categories"]:
        if (
            not isinstance(categorie, dict)
            or any(not isinstance(categorie.get(cle), str) or not categorie[cle].strip()
                   for cle in ("categorie", "colonne_nombre", "colonne_pourcentage_image"))
            or categorie.get("mode_comptage") not in ("instances", "presence")
        ):
            raise ValueError("Chaque catégorie OneFormer doit préciser ses colonnes et son mode de comptage.")
    if any(
        colonne not in fiche["entrees"] or not isinstance(valeur, (int, float)) or not np.isfinite(valeur)
        for colonne, valeur in scene["medianes"].items()
    ):
        raise ValueError("Les médianes OneFormer doivent être finies et associées à des entrées du modèle.")


def lister_modeles(dossier=DOSSIER_MODELES):
    """Lit le nom des modèles disponibles sans charger leurs paramètres."""
    catalogue = {}
    archives = (*dossier.glob("*/entraines/*.zip"), *dossier.glob("*.zip"))
    for chemin in sorted(archives):
        with ZipFile(chemin) as archive:
            fiche = json.loads(archive.read("fiche.json"))
            verifier_fiche(fiche)
        catalogue[chemin] = fiche["nom"]
    return catalogue


def charger_modele(chemin):
    """Charge la fiche et le modèle depuis le même fichier publié localement."""
    with ZipFile(chemin) as archive:
        fiche = json.loads(archive.read("fiche.json"))
        verifier_fiche(fiche)
        with archive.open("modele.joblib") as fichier:
            modele = joblib.load(fichier)
    if not callable(getattr(modele, "predict", None)):
        raise ValueError("Le modèle enregistré doit fournir predict(X).")
    return modele, fiche


def lire_evaluation_test(chemin):
    """Lit la fiche et, si elles sont incluses, les prédictions du test."""
    with ZipFile(chemin) as archive:
        fiche = json.loads(archive.read("fiche.json"))
        verifier_fiche(fiche)
        if "predictions-test.csv" not in archive.namelist():
            return fiche, None
        with archive.open("predictions-test.csv") as fichier:
            return fiche, pd.read_csv(fichier)


def lire_validation_croisee(chemin):
    """Lit les scores par pli disponibles dans l’archive."""
    with ZipFile(chemin) as archive:
        if "validation-croisee.csv" not in archive.namelist():
            return None
        with archive.open("validation-croisee.csv") as fichier:
            return pd.read_csv(fichier)


def publier_modele(chemin, modele, fiche, exemple, *, predictions_test=None, validation_croisee=None):
    """Vérifie une prédiction et publie le ZIP complet en une seule opération."""
    chemin = Path(chemin)
    if chemin.suffix != ".zip":
        raise ValueError("Le fichier du modèle doit se terminer par .zip.")
    verifier_fiche(fiche)
    if type(modele).__module__ == "__main__" or "<locals>" in type(modele).__qualname__:
        raise ValueError("Placer la classe du modèle dans un module Python importable.")
    if not callable(getattr(modele, "predict", None)):
        raise ValueError("Le modèle doit fournir predict(X).")
    if exemple.empty or list(exemple.columns) != ["expert", *fiche["entrees"]]:
        raise ValueError("Fournir un exemple avec la colonne expert et les entrées dans l’ordre de la fiche.")
    predit = np.asarray(modele.predict(exemple), dtype=float)
    if predit.shape != (len(exemple), len(CIBLES)) or not np.isfinite(predit).all():
        raise ValueError("La prédiction doit donner trois valeurs finies par ligne.")

    if predictions_test is not None:
        colonnes = [f"pred_{cible}" for cible in CIBLES]
        if (
            list(predictions_test.columns) != IDENTIFIANTS + colonnes
            or predictions_test.empty
            or predictions_test.duplicated(IDENTIFIANTS).any()
            or not np.isfinite(predictions_test[colonnes].to_numpy(dtype=float)).all()
        ):
            raise ValueError("Le test doit fournir une prédiction finie par paire photo–expert.")
        evaluation = fiche.get("evaluation")
        if not isinstance(evaluation, dict) or not isinstance(evaluation.get("sha256_dataset"), str):
            raise ValueError("Indiquer l’empreinte du CSV utilisé pour les prédictions de test.")

    if validation_croisee is not None:
        cles = ["pli", "cible"]
        mesures = ["MAE", "RMSE", "R²", "Biais"]
        if (
            list(validation_croisee.columns) != cles + mesures
            or validation_croisee.empty
            or validation_croisee[cles].isna().any().any()
            or validation_croisee.duplicated(cles).any()
            or not validation_croisee["cible"].isin(CIBLES).all()
            or not np.isfinite(validation_croisee[["MAE", "RMSE", "Biais"]].to_numpy(dtype=float)).all()
            or np.isinf(validation_croisee["R²"].to_numpy(dtype=float)).any()
        ):
            raise ValueError("Fournir les métriques de validation pour chaque couple pli et cible.")

    chemin.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=chemin.parent) as dossier:
        modele_temp = Path(dossier) / "modele.joblib"
        archive_temp = Path(dossier) / chemin.name
        joblib.dump(modele, modele_temp)
        with ZipFile(archive_temp, "w", compression=ZIP_DEFLATED) as archive:
            archive.write(modele_temp, "modele.joblib")
            archive.writestr("fiche.json", json.dumps(fiche, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
            for nom, table in (
                ("predictions-test.csv", predictions_test),
                ("validation-croisee.csv", validation_croisee),
            ):
                if table is not None:
                    with archive.open(nom, "w") as fichier:
                        table.to_csv(fichier, index=False, encoding="utf-8")
        archive_temp.replace(chemin)

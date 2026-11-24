"""Chargement du dataset, partitions par photo et métriques FiveK."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DOSSIER_FINAL = PROJECT_DIR / "DATASET" / "fivek_final"
DATASET_PAR_DEFAUT = DOSSIER_FINAL / "fivek_0001_5000_oneformer_top10_seuil0p5.csv"
IDENTIFIANTS = ["photo_id", "expert"]
CIBLES = ["delta_luminosite", "delta_contraste", "delta_chroma"]
EXPERTS = ["A", "B", "C", "D", "E"]


@dataclass
class DatasetFiveK:
    donnees: pd.DataFrame
    entrees: list[str]
    cibles: list[str]
    schema: dict = field(default_factory=dict)
    source: str = ""


def charger_dataset(csv, schema=None, source: str = "") -> DatasetFiveK:
    """Charge le CSV final et son schéma JSON.

    `csv` peut être un chemin ou un fichier ouvert. Sans `schema`, le JSON portant
    le même nom que le CSV est utilisé s’il existe. À défaut, les entrées sont
    toutes les colonnes numériques autres que les identifiants et les cibles.
    """
    donnees = pd.read_csv(csv)
    if isinstance(csv, (str, Path)):
        source = source or str(csv)
        chemin_schema = Path(csv).with_suffix(".json")
        if schema is None and chemin_schema.is_file():
            schema = json.loads(chemin_schema.read_text(encoding="utf-8"))
    schema = schema or {}

    manquantes = [c for c in IDENTIFIANTS if c not in donnees.columns]
    if manquantes:
        raise ValueError(f"Colonnes d’identification absentes du CSV : {manquantes}")
    cibles = schema.get("cibles") or [c for c in CIBLES if c in donnees.columns]
    if not cibles or any(c not in donnees.columns for c in cibles):
        raise ValueError(f"Cibles absentes du CSV. Attendues : {cibles or CIBLES}")
    if schema.get("entrees"):
        entrees = list(schema["entrees"])
        absentes = [c for c in entrees if c not in donnees.columns]
        if absentes:
            raise ValueError(f"Entrées du schéma absentes du CSV : {absentes[:10]}")
    else:
        exclues = set(IDENTIFIANTS) | set(cibles) | {"nom_photo"}
        exclues |= {c for c in donnees.columns if c.endswith("_expert")}
        entrees = [
            c for c in donnees.columns
            if c not in exclues and pd.api.types.is_numeric_dtype(donnees[c])
        ]
    donnees["expert"] = donnees["expert"].astype(str)
    return DatasetFiveK(donnees, entrees, list(cibles), schema, source)


def controles_dataset(ds: DatasetFiveK) -> pd.DataFrame:
    """Vérifications simples de cohérence, une ligne par contrôle."""
    d = ds.donnees
    colonnes = ds.entrees + ds.cibles
    valeurs = d[colonnes].to_numpy(dtype=float)
    par_photo = d.groupby("photo_id")["expert"].nunique()
    constantes = [c for c in ds.entrees if d[c].nunique() <= 1]
    fuites = [c for c in ds.entrees if c.endswith("_expert") or c.startswith("delta_")]
    lignes = [
        ("Paires photo–expert uniques", not d.duplicated(IDENTIFIANTS).any(),
         f"{d.duplicated(IDENTIFIANTS).sum()} doublon(s)"),
        ("Valeurs numériques finies", bool(np.isfinite(valeurs).all()),
         f"{int((~np.isfinite(valeurs)).sum())} valeur(s) manquante(s) ou infinie(s)"),
        ("Experts A à E uniquement", bool(d["expert"].isin(EXPERTS).all()),
         ", ".join(sorted(d["expert"].unique()))),
        ("Cinq experts par photo", bool(par_photo.eq(len(EXPERTS)).all()),
         f"{int(par_photo.ne(len(EXPERTS)).sum())} photo(s) incomplète(s)"),
        ("Aucune colonne experte ou cible parmi les entrées", not fuites,
         ", ".join(fuites) or "aucune"),
        ("Aucune entrée constante", not constantes, ", ".join(constantes) or "aucune"),
    ]
    return pd.DataFrame(lignes, columns=["Contrôle", "OK", "Détail"])


def partition_par_photo(donnees: pd.DataFrame, part_test: float = 0.2, graine: int = 0):
    """Renvoie les masques booléens entraînement et test, groupés par `photo_id`."""
    photos = np.sort(donnees["photo_id"].unique())
    rng = np.random.default_rng(graine)
    n_test = max(1, int(round(part_test * len(photos))))
    photos_test = rng.choice(photos, size=n_test, replace=False)
    test = donnees["photo_id"].isin(photos_test).to_numpy()
    return ~test, test


def plis_par_photo(donnees: pd.DataFrame, n_plis: int = 5, graine: int = 0):
    """Génère les masques (entraînement, test) d’une validation croisée groupée par photo."""
    photos = donnees["photo_id"].unique()
    rng = np.random.default_rng(graine)
    rng.shuffle(photos)
    for groupe in np.array_split(photos, n_plis):
        test = donnees["photo_id"].isin(groupe).to_numpy()
        yield ~test, test


def metriques(vrai: np.ndarray, predit: np.ndarray, cibles: list[str]) -> pd.DataFrame:
    vrai = np.asarray(vrai, dtype=float)
    predit = np.asarray(predit, dtype=float)
    erreur = predit - vrai
    variance = ((vrai - vrai.mean(axis=0)) ** 2).sum(axis=0)
    r2 = 1 - (erreur ** 2).sum(axis=0) / np.where(variance == 0, np.nan, variance)
    return pd.DataFrame(
        {
            "MAE": np.abs(erreur).mean(axis=0),
            "RMSE": np.sqrt((erreur ** 2).mean(axis=0)),
            "R²": r2,
            "Biais": erreur.mean(axis=0),
        },
        index=pd.Index(cibles, name="cible"),
    )


@dataclass
class ResultatEvaluation:
    metriques: pd.DataFrame
    predictions: pd.DataFrame


def evaluer_predictions(donnees_test, predictions, cibles=CIBLES) -> ResultatEvaluation:
    """Calcule les métriques après appariement par photo et expert."""
    colonnes_predites = [f"pred_{cible}" for cible in cibles]
    if list(predictions.columns) != IDENTIFIANTS + colonnes_predites:
        raise ValueError("Les prédictions doivent contenir les identifiants et les trois cibles prédites.")
    if predictions.duplicated(IDENTIFIANTS).any() or len(predictions) != len(donnees_test):
        raise ValueError("Le nombre de paires uniques ne correspond pas au test.")
    table = donnees_test[IDENTIFIANTS + cibles].merge(
        predictions, on=IDENTIFIANTS, how="left", validate="one_to_one",
    )
    predit = table[colonnes_predites].to_numpy(dtype=float)
    if not np.isfinite(predit).all():
        raise ValueError("Les paires du test doivent toutes avoir une prédiction finie.")
    return ResultatEvaluation(metriques(table[cibles].to_numpy(), predit, cibles), table)


def metriques_par_expert(resultat: ResultatEvaluation, cibles: list[str]) -> pd.DataFrame:
    p = resultat.predictions
    tables = {
        expert: metriques(g[cibles].to_numpy(), g[[f"pred_{c}" for c in cibles]].to_numpy(), cibles)
        for expert, g in p.groupby("expert")
    }
    return pd.concat(tables, names=["expert"])

"""Chargement du dataset final et évaluation des modèles du FiveK.

Les partitions regroupent les cinq retouches d’une photo par `photo_id`, comme le
recommande le dictionnaire des variables, pour éviter qu’une même photo se trouve
à la fois à l’entraînement et au test.

Utilisation en ligne de commande :

    python interface/fivek_evaluation.py DATASET/fivek_final/fivek_0001_5000_oneformer_top10_seuil0p5.csv
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from fivek_modeles import MODELES, creer_modele


PROJECT_DIR = Path(__file__).resolve().parents[1]
DOSSIER_FINAL = PROJECT_DIR / "DATASET" / "fivek_final"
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


def lister_datasets(dossier: Path = DOSSIER_FINAL) -> list[Path]:
    return sorted(dossier.glob("*.csv")) if dossier.is_dir() else []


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
    modele: str
    metriques: pd.DataFrame
    predictions: pd.DataFrame


def evaluer(ds: DatasetFiveK, nom_modele: str, entrainement, test) -> ResultatEvaluation:
    """Entraîne un modèle sur `entrainement` et l’évalue sur `test` (masques booléens)."""
    d = ds.donnees
    X = d[["expert", *ds.entrees]]
    y = d[ds.cibles]
    modele = creer_modele(nom_modele).fit(X[entrainement], y[entrainement])
    predit = np.asarray(modele.predict(X[test]), dtype=float)
    if predit.shape != (int(test.sum()), len(ds.cibles)):
        raise ValueError(f"{nom_modele} renvoie une prédiction de forme {predit.shape}.")
    predictions = d.loc[test, IDENTIFIANTS + ds.cibles].reset_index(drop=True)
    for i, cible in enumerate(ds.cibles):
        predictions[f"pred_{cible}"] = predit[:, i]
    return ResultatEvaluation(nom_modele, metriques(y[test].to_numpy(), predit, ds.cibles), predictions)


def evaluer_validation_croisee(ds: DatasetFiveK, nom_modele: str, n_plis: int = 5, graine: int = 0):
    """Moyenne et écart-type des métriques sur des plis groupés par photo."""
    tables = [
        evaluer(ds, nom_modele, entrainement, test).metriques
        for entrainement, test in plis_par_photo(ds.donnees, n_plis, graine)
    ]
    empile = pd.concat(tables, keys=range(len(tables)), names=["pli"])
    return empile.groupby("cible").mean().reindex(ds.cibles), empile.groupby("cible").std().reindex(ds.cibles)


def metriques_par_expert(resultat: ResultatEvaluation, cibles: list[str]) -> pd.DataFrame:
    p = resultat.predictions
    tables = {
        expert: metriques(g[cibles].to_numpy(), g[[f"pred_{c}" for c in cibles]].to_numpy(), cibles)
        for expert, g in p.groupby("expert")
    }
    return pd.concat(tables, names=["expert"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="?", help="CSV final du notebook 04 (par défaut, le premier de DATASET/fivek_final).")
    parser.add_argument("--part-test", type=float, default=0.2)
    parser.add_argument("--graine", type=int, default=0)
    parser.add_argument("--modeles", nargs="*", default=list(MODELES), help="Noms des modèles à évaluer.")
    args = parser.parse_args()

    chemin = Path(args.csv) if args.csv else next(iter(lister_datasets()), None)
    if chemin is None:
        parser.error(f"Aucun CSV dans {DOSSIER_FINAL}. Indiquer le chemin du dataset final.")
    ds = charger_dataset(chemin)
    print(f"{chemin.name} · {len(ds.donnees)} lignes · {ds.donnees['photo_id'].nunique()} photos · "
          f"{len(ds.entrees)} entrées · cibles {', '.join(ds.cibles)}")
    print(controles_dataset(ds).to_string(index=False))
    entrainement, test = partition_par_photo(ds.donnees, args.part_test, args.graine)
    print(f"\nEntraînement {entrainement.sum()} lignes · test {test.sum()} lignes (groupé par photo)\n")
    for nom in args.modeles:
        resultat = evaluer(ds, nom, entrainement, test)
        print(f"== {nom}")
        print(resultat.metriques.round(4).to_string(), "\n")


if __name__ == "__main__":
    main()

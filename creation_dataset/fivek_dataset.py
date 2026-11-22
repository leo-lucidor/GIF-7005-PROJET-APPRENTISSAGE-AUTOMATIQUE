"""Génère la table d'apprentissage du FiveK à partir des DNG et des TIFF."""

from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import sleep

import imagecodecs
import pandas as pd
import rawpy

from fivek_features import FEATURE_COLUMNS, measure_features
import fivek_images as images


METRICS = ("luminosite", "contraste", "chroma")
SCENE_COLUMNS = ("lieu", "moment", "eclairage", "sujet")
ID_COLUMNS = ("photo_id", "nom_photo", "expert")
IMAGE_FIELDS = (*METRICS, "largeur", "hauteur")
IMAGE_COLUMNS = tuple(f"{field}_{version}" for version in ("base", "expert") for field in IMAGE_FIELDS)
STORED_COLUMNS = (*ID_COLUMNS, *IMAGE_COLUMNS)
IMAGE_ERRORS = (OSError, ValueError, KeyError, IndexError, rawpy.LibRawError, imagecodecs.CmsError)
DEFAULT_OUTPUT = images.DATASET_DIR / "fivek_tables" / "libraw_natif"


def _read_lab(reader, path):
    rgb, profile = reader(path)
    height, width = rgb.shape[:2]
    return images.to_lab(rgb, profile), width, height


def _measure_image(lab, width, height):
    return (*images._measure_lab_lightness(lab), images._mean_chroma(lab), width, height)


@contextmanager
def _expert_tiff(expert, filename, output_dir):
    cached = images.EXPERT_TIFF_DIR / expert / filename
    if images._is_complete_expert_tiff(cached):
        yield cached
        return

    with TemporaryDirectory(prefix="fivek-tiff-", dir=output_dir) as temporary_dir:
        path = Path(temporary_dir) / filename
        images._download_expert_tiff(images._expert_tiff_url(expert, filename), path)
        yield path


def _previous_expert_measurements(output_dir, first, last):
    # Les TIFF et leurs mesures sont indépendants du développement du RAW.
    previous_dir = DEFAULT_OUTPUT.parent if output_dir.resolve() == DEFAULT_OUTPUT.resolve() else output_dir
    path = previous_dir / "mesures_v1.sqlite3"
    if not path.is_file():
        return {}
    columns = ", ".join(f"{field}_expert" for field in IMAGE_FIELDS)
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        return {
            (name, expert): tuple(measurements)
            for name, expert, *measurements in db.execute(
                f"SELECT nom_photo, expert, {columns} FROM mesures WHERE photo_id BETWEEN ? AND ?",
                (first, last),
            )
        }


def _save_row(db, query, row):
    for attempt in range(1, 4):
        try:
            with db:
                db.execute(query, row)
            return
        except sqlite3.OperationalError as error:
            if str(error) != "unable to open database file":
                raise
            if attempt == 3:
                raise sqlite3.OperationalError(
                    f"Impossible d’enregistrer la photo {row[0]:04d} dans SQLite après trois tentatives."
                ) from error
            print(f"SQLite · Photo {row[0]:04d} · Écriture temporairement indisponible, nouvel essai.", flush=True)
            sleep(attempt)


def _export_csv(db, first, last, categories, destination):
    with db:
        # Deux exécutions de la même plage ne doivent pas remplacer un CSV plus récent.
        db.execute("BEGIN IMMEDIATE")
        rows = pd.read_sql_query(
            "SELECT * FROM mesures WHERE photo_id BETWEEN ? AND ? ORDER BY photo_id, expert",
            db, params=(first, last),
        )
        features = pd.read_sql_query(
            "SELECT * FROM variables_base_v1 WHERE photo_id BETWEEN ? AND ?",
            db, params=(first, last),
        )
        dataset = rows.merge(categories, on="nom_photo", how="left", validate="many_to_one")
        dataset = dataset.merge(features, on="photo_id", how="left", validate="many_to_one")
        for metric in METRICS:
            dataset[f"delta_{metric}"] = dataset[f"{metric}_expert"] - dataset[f"{metric}_base"]

        dataset = dataset.loc[:, [
            *ID_COLUMNS, "sujet", "lieu", "moment", "eclairage", *IMAGE_COLUMNS,
            *(f"delta_{metric}" for metric in METRICS), *FEATURE_COLUMNS,
        ]]
        with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as temporary:
            partial = Path(temporary.name)
        try:
            dataset.to_csv(partial, index=False)
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)
    return dataset


def generate_dataset(first, last, *, output_dir=DEFAULT_OUTPUT):
    """Génère le CSV de la plage inclusive et reprend les paires déjà mesurées."""
    if not 1 <= first <= last <= 5000:
        raise ValueError("La plage doit respecter 1 ≤ première photo ≤ dernière photo ≤ 5000.")

    originals = images._raw_paths(first, last)
    categories = pd.read_csv(
        images.RAW_DIR.parent / "categories.txt", header=None,
        names=("nom_photo", *SCENE_COLUMNS), dtype=str,
    )
    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"fivek_{first:04d}_{last:04d}.csv"
    previous_experts = _previous_expert_measurements(output_dir, first, last)
    errors = []
    image_fields = ", ".join(
        f"{column} {'INTEGER' if column.startswith(('largeur_', 'hauteur_')) else 'REAL'} NOT NULL"
        for column in IMAGE_COLUMNS
    )
    placeholders = ", ".join("?" for _ in STORED_COLUMNS)
    feature_fields = ", ".join(f"{column} REAL NOT NULL" for column in FEATURE_COLUMNS)
    feature_placeholders = ", ".join("?" for _ in range(1 + len(FEATURE_COLUMNS)))

    with closing(sqlite3.connect(output_dir / "mesures_v2.sqlite3", timeout=30)) as db:
        # Réutilise le journal pendant la génération au lieu de le recréer à chaque ligne.
        db.execute("PRAGMA journal_mode = WAL").fetchone()
        db.execute(f"""
            CREATE TABLE IF NOT EXISTS mesures (
                photo_id INTEGER NOT NULL, nom_photo TEXT NOT NULL, expert TEXT NOT NULL,
                {image_fields}, PRIMARY KEY (photo_id, expert)
            )
        """)
        db.execute(f"""
            CREATE TABLE IF NOT EXISTS variables_base_v1 (
                photo_id INTEGER PRIMARY KEY, {feature_fields}
            )
        """)
        completed = set(db.execute(
            "SELECT photo_id, expert FROM mesures WHERE photo_id BETWEEN ? AND ?", (first, last),
        ))
        described = {row[0] for row in db.execute(
            "SELECT photo_id FROM variables_base_v1 WHERE photo_id BETWEEN ? AND ?", (first, last),
        )}
        total_photos = last - first + 1
        total = total_photos * len(images.EXPERTS)
        print(f"{total} paires demandées, dont {len(completed)} déjà mesurées.", flush=True)
        print(f"Variables candidates à calculer pour {total_photos - len(described)} photos.", flush=True)

        for photo_id in range(first, last + 1):
            position = photo_id - first + 1
            if position == 1 or position % 10 == 0 or photo_id == last:
                print(f"Photo {photo_id:04d} ({position}/{total_photos})", flush=True)
            pending = [expert for expert in images.EXPERTS if (photo_id, expert) not in completed]
            needs_features = photo_id not in described
            if not pending and not needs_features:
                continue

            raw_path = originals.get(photo_id)
            try:
                if raw_path is None:
                    raise FileNotFoundError(f"DNG {photo_id:04d} introuvable dans {images.RAW_DIR}.")
                lab, width, height = _read_lab(images.read_full_dng, raw_path)
                base = _measure_image(lab, width, height) if pending else None
                features = measure_features(lab) if needs_features else None
            except IMAGE_ERRORS as error:
                errors.append((photo_id, ", ".join(pending) or "—", f"DNG de base · {error}"))
                continue

            del lab
            if features is not None:
                _save_row(
                    db,
                    f"INSERT INTO variables_base_v1 VALUES ({feature_placeholders}) "
                    "ON CONFLICT(photo_id) DO NOTHING",
                    (photo_id, *features),
                )

            filename = raw_path.with_suffix(".tif").name
            for expert in pending:
                try:
                    edited = previous_experts.get((raw_path.stem, expert))
                    if edited is None:
                        with _expert_tiff(expert, filename, output_dir) as path:
                            edited = _measure_image(*_read_lab(images.read_full_expert_tiff, path))
                except (*IMAGE_ERRORS, RuntimeError) as error:
                    errors.append((photo_id, expert, str(error)))
                    continue
                _save_row(
                    db,
                    f"INSERT INTO mesures VALUES ({placeholders}) "
                    "ON CONFLICT(photo_id, expert) DO NOTHING",
                    (photo_id, raw_path.stem, expert, *base, *edited),
                )

        dataset = _export_csv(db, first, last, categories, destination)

    failures = pd.DataFrame(errors, columns=("photo_id", "expert", "erreur"))
    return dataset, failures, destination

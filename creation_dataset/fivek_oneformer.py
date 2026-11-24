"""Mesure les catégories et leur surface sur les DNG du FiveK avec OneFormer."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
from statistics import mean, median
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import monotonic
from types import SimpleNamespace
from urllib.request import urlopen
import venv

import imagecodecs
import numpy as np
from PIL import Image
import rawpy

import fivek_images as images


MODEL_ID = "shi-labs/oneformer_ade20k_swin_tiny"
MODEL_REVISION = "05f2812b1eccf9909b3897777450f8d68148cafc"
MODEL_SHA256 = "909b07dbf4129c2bbb8df4498e35dcd46f305e3ec45329d3ff6d4f0360de27f3"
LABELS_SHA256 = "9d47d3bf5cedeefee0a41888b069bde254bf614f738ae43e4b423d1b2f321427"
MODEL_FILES = (
    "config.json", "preprocessor_config.json", "tokenizer_config.json",
    "special_tokens_map.json", "vocab.json", "merges.txt", "pytorch_model.bin",
)
TORCH_VERSION = "2.14.1"
TRANSFORMERS_VERSION = "4.57.3"
LONG_EDGE = 640
CONFIDENCE = 0.50
MASK_THRESHOLD = 0.50
OVERLAP_THRESHOLD = 0.80
DEFAULT_OUTPUT = images.DATASET_DIR / "fivek_detections" / "oneformer_fivek_libraw_natif"
PHOTO_COLUMNS = (
    "photo_id", "nom_photo", "statut", "developpement", "erreur", "largeur", "hauteur",
    "nombre_instances", "nombre_categories", "part_image_etiquetee",
)
CATEGORY_COLUMNS = (
    "photo_id", "nom_photo", "categorie", "libelle_ade20k", "type_categorie", "nombre_instances",
    "pixels_couverts", "pixels_image", "part_image", "pourcentage_image", "score_max",
)
FREQUENCY_COLUMNS = (
    "categorie", "type_categorie", "photos_detectees", "pourcentage_photos", "total_instances",
    "pourcentage_image_moyen_si_detecte", "pourcentage_image_median_si_detecte", "pourcentage_image_max",
)


def charger_selection():
    """Charge la sélection du notebook 03 et détermine ses colonnes."""
    chemin = Path(__file__).with_name("selection_oneformer.json")
    selection = json.loads(chemin.read_text(encoding="utf-8"))
    if not CONFIDENCE <= selection["seuil_score_max_strict"] < 1:
        raise ValueError("Le seuil de la sélection OneFormer est hors limites.")
    noms = set()
    for categorie in selection["categories"]:
        nom = categorie["categorie"]
        suffixe = re.sub(r"[^a-z0-9]+", "_", nom.lower()).strip("_")
        if not suffixe or suffixe in noms or categorie["type"] not in ("objet", "surface"):
            raise ValueError(f"Catégorie OneFormer invalide ou en double ({nom}).")
        noms.add(suffixe)
        categorie["mode_comptage"] = "instances" if categorie["type"] == "objet" else "presence"
        categorie["colonne_nombre"] = f"nb_{suffixe}"
        categorie["colonne_pourcentage_image"] = f"pourcentage_{suffixe}"
    if not noms:
        raise ValueError("La sélection OneFormer doit contenir au moins une catégorie.")
    return selection


def _load_labelling_model(weights_dir, threads):
    global torch, processor, model, labels

    import torch
    from transformers import OneFormerForUniversalSegmentation, OneFormerImageProcessor, OneFormerProcessor
    from transformers import CLIPTokenizer

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    # Le processeur peut lire le vocabulaire directement depuis le dossier local.
    config = json.loads((weights_dir / "preprocessor_config.json").read_text())
    config["repo_path"] = str(weights_dir)
    image_processor = OneFormerImageProcessor(**config)
    tokenizer = CLIPTokenizer.from_pretrained(weights_dir, local_files_only=True)
    processor = OneFormerProcessor(image_processor=image_processor, tokenizer=tokenizer)
    model = OneFormerForUniversalSegmentation.from_pretrained(
        weights_dir, local_files_only=True, weights_only=True,
    ).eval()
    labels = json.loads((weights_dir / "ade20k_panoptic.json").read_text())


def preparer_image(rgb, profile):
    """Prépare une image RGB selon les réglages du notebook 03."""
    srgb = imagecodecs.cms_transform(
        rgb, profile, images.srgb_profile, colorspace="rgb", outcolorspace="rgb",
        outdtype=np.uint8, intent=images.RELATIVE_COLORIMETRIC,
    )
    picture = Image.fromarray(srgb)
    picture.thumbnail((LONG_EDGE, LONG_EDGE), Image.Resampling.LANCZOS)
    return picture


def _develop(path):
    rgb, profile = images.read_full_dng(path)
    return preparer_image(rgb, profile), images.RAW_DEVELOPMENT


def _analyse(task, preparation=None, device="cpu"):
    photo_id, path = task
    try:
        picture, development = _develop(path) if preparation is None else preparation.result()
    except (OSError, ValueError, IndexError, KeyError, rawpy.LibRawError, imagecodecs.CmsError) as error:
        return (photo_id, path.stem, "echec_dng", "", str(error), None, None, None, None, None), []
    return analyser_image(picture, photo_id, path.stem, development, device)


def analyser_image(picture, photo_id, nom_photo, development, device="cpu"):
    """Applique OneFormer à une image déjà préparée et agrège les masques."""
    with torch.inference_mode():
        inputs = processor(images=picture, task_inputs=["panoptic"], return_tensors="pt")
        outputs = model(**inputs.to(device))
        if device != "cpu":
            outputs = SimpleNamespace(
                class_queries_logits=outputs.class_queries_logits.cpu(),
                masks_queries_logits=outputs.masks_queries_logits.cpu(),
            )
        prediction, = processor.post_process_panoptic_segmentation(
            outputs, threshold=CONFIDENCE, mask_threshold=MASK_THRESHOLD,
            overlap_mask_area_threshold=OVERLAP_THRESHOLD, label_ids_to_fuse=set(),
            target_sizes=[(picture.height, picture.width)],
        )

    groups = defaultdict(list)
    segments = prediction["segments_info"]
    if segments:
        segmentation = prediction["segmentation"].numpy()
        pixel_counts = np.bincount(segmentation.ravel())
        for segment in segments:
            index = segment["id"]
            if index < len(pixel_counts) and pixel_counts[index]:
                groups[segment["label_id"]].append((int(pixel_counts[index]), segment["score"]))

    rows = []
    area = picture.width * picture.height
    for label_id, labelled_segments in groups.items():
        label = labels[str(label_id)]
        name = label["name"].strip()
        is_object = bool(label["isthing"])
        pixels = sum(pixel_count for pixel_count, _ in labelled_segments)
        rows.append((
            photo_id, nom_photo, name.split(",")[0].strip(), name, "objet" if is_object else "surface",
            len(labelled_segments) if is_object else None, pixels, area, round(pixels / area, 9),
            round(100 * pixels / area, 6), max(score for _, score in labelled_segments),
        ))
    covered = sum(row[6] for row in rows)
    if covered > area:
        raise ValueError(f"Les masques de la photo {photo_id:04d} se recouvrent.")
    status = "ok" if rows else "aucune_detection"
    photo = (
        photo_id, nom_photo, status, development, "", picture.width, picture.height,
        sum(row[5] or 0 for row in rows), len(rows), round(covered / area, 9),
    )
    return photo, rows


def _open_database(db):
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE IF NOT EXISTS photos (
            photo_id INTEGER PRIMARY KEY, nom_photo TEXT NOT NULL, statut TEXT NOT NULL,
            developpement TEXT NOT NULL, erreur TEXT NOT NULL, largeur INTEGER, hauteur INTEGER,
            nombre_instances INTEGER, nombre_categories INTEGER, part_image_etiquetee REAL
        );
        CREATE TABLE IF NOT EXISTS categories (
            photo_id INTEGER NOT NULL, nom_photo TEXT NOT NULL, categorie TEXT NOT NULL,
            libelle_ade20k TEXT NOT NULL, type_categorie TEXT NOT NULL, nombre_instances INTEGER,
            pixels_couverts INTEGER NOT NULL, pixels_image INTEGER NOT NULL, part_image REAL NOT NULL,
            pourcentage_image REAL NOT NULL, score_max REAL NOT NULL, PRIMARY KEY (photo_id, categorie)
        );
    """)


def _save_photo(db, photo, categories):
    with db:
        db.execute("REPLACE INTO photos VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", photo)
        db.execute("DELETE FROM categories WHERE photo_id = ?", (photo[0],))
        db.executemany("INSERT INTO categories VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", categories)


def _write_csv(path, columns, rows):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)
    temporary.replace(path)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _exports_complets(destination, limite):
    try:
        bilan = json.loads((destination / "bilan.json").read_text())
        if not bilan["photos_demandees"] == bilan["photos_traitees"] == bilan["photos_analysees"] == limite:
            return False
        with (destination / "photos_analysees.csv").open(newline="") as file:
            reader = csv.DictReader(file)
            if not set(PHOTO_COLUMNS).issubset(reader.fieldnames or []):
                return False
            ids = [
                int(row["photo_id"])
                if row["statut"] in ("ok", "aucune_detection")
                and row["developpement"] == images.RAW_DEVELOPMENT else 0
                for row in reader
            ]
        if ids != list(range(1, limite + 1)):
            return False
        for filename, columns, count in (
            ("categories_par_photo.csv", CATEGORY_COLUMNS, bilan["couples_photo_categorie"]),
            ("frequence_categories.csv", FREQUENCY_COLUMNS, bilan["categories_detectees"]),
        ):
            with (destination / filename).open(newline="") as file:
                reader = csv.DictReader(file)
                if not set(columns).issubset(reader.fieldnames or []) or sum(1 for _ in reader) != count:
                    return False
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


def _photos_deja_analysees(db, limite):
    return {
        row[0] for row in db.execute(
            "SELECT photo_id FROM photos WHERE photo_id BETWEEN 1 AND ? "
            "AND statut IN ('ok', 'aucune_detection') AND developpement = ?",
            (limite, images.RAW_DEVELOPMENT),
        )
    }


def _run_visible(command):
    with subprocess.Popen(
        command, cwd=Path(__file__).parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, start_new_session=os.name != "nt",
    ) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
        except KeyboardInterrupt:
            if os.name == "nt":
                process.terminate()
            else:
                os.killpg(process.pid, signal.SIGTERM)
            raise
        returncode = process.wait()
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def _oneformer_python(destination):
    try:
        if version("torch") == TORCH_VERSION and version("transformers") == TRANSFORMERS_VERSION:
            return Path(sys.executable)
    except PackageNotFoundError:
        pass

    environment = destination.parent / ".venv_oneformer"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    ready = environment / f".torch-{TORCH_VERSION}-transformers-{TRANSFORMERS_VERSION}"
    if not python.is_file() or not ready.is_file():
        print("Préparation de l’environnement Python OneFormer.", flush=True)
        venv.EnvBuilder(system_site_packages=True, with_pip=True).create(environment)
        _run_visible([
            str(python), "-m", "pip", "install", "--no-cache-dir",
            "-r", str(Path(__file__).with_name("requirements.txt")),
            f"torch=={TORCH_VERSION}", f"transformers=={TRANSFORMERS_VERSION}",
        ])
        ready.touch()
    return python


def assurer_exports(destination=DEFAULT_OUTPUT, limite=5000):
    """Lit les exports existants ou reprend seulement les images manquantes."""
    destination = Path(destination).resolve()
    if not 1 <= limite <= 5000:
        raise ValueError("Le nombre de photos doit être compris entre 1 et 5 000.")
    if _exports_complets(destination, limite):
        print(f"Résultats existants réutilisés pour {limite} photos.")
        return

    database = destination / "mesures.sqlite3"
    if database.is_file():
        with closing(sqlite3.connect(database)) as db:
            _open_database(db)
            if len(_photos_deja_analysees(db, limite)) == limite:
                _export(db, destination, limite)
                print(f"CSV réexportés depuis la base OneFormer, sans recalcul des {limite} photos.")
                return

    python = _oneformer_python(destination)
    _run_visible([
        str(python), "-u", str(Path(__file__).resolve()), "--destination", str(destination),
        "--limite", str(limite),
    ])


def _telecharger_checkpoint(destination):
    weights_dir = destination.parent / "modeles" / "oneformer_ade20k_swin_tiny"
    weights_dir.mkdir(parents=True, exist_ok=True)
    model_url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}"
    labels_url = "https://huggingface.co/datasets/shi-labs/oneformer_demo/resolve/main/ade20k_panoptic.json"
    for filename, url in [(name, f"{model_url}/{name}") for name in MODEL_FILES] + [
        ("ade20k_panoptic.json", labels_url),
    ]:
        path = weights_dir / filename
        expected = {"pytorch_model.bin": MODEL_SHA256, "ade20k_panoptic.json": LABELS_SHA256}.get(filename)
        if path.is_file() and (expected is None or _sha256(path) == expected):
            continue
        print(f"Téléchargement du fichier OneFormer {filename}.", flush=True)
        with NamedTemporaryFile(dir=weights_dir, delete=False) as file:
            temporary = Path(file.name)
        try:
            with temporary.open("wb") as file:
                with urlopen(url + "?download=true", timeout=90) as response:
                    shutil.copyfileobj(response, file)
            if expected is not None and _sha256(temporary) != expected:
                raise ValueError(f"Empreinte incorrecte pour le fichier OneFormer {filename}.")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return weights_dir


def _export(db, destination, limit):
    photos = list(db.execute(
        "SELECT * FROM photos WHERE photo_id BETWEEN 1 AND ? "
        "AND (developpement = ? OR statut = 'echec_dng') ORDER BY photo_id",
        (limit, images.RAW_DEVELOPMENT),
    ))
    categories = list(db.execute(
        "SELECT categories.* FROM categories JOIN photos USING (photo_id) "
        "WHERE photo_id BETWEEN 1 AND ? AND developpement = ? "
        "ORDER BY photo_id, pixels_couverts DESC",
        (limit, images.RAW_DEVELOPMENT),
    ))
    successful = [p for p in photos if p["statut"] != "echec_dng"]
    grouped = defaultdict(list)
    for row in categories:
        grouped[row["categorie"]].append(row)

    frequencies = []
    for name, rows in grouped.items():
        shares = [100 * r["pixels_couverts"] / r["pixels_image"] for r in rows]
        kind = rows[0]["type_categorie"]
        count = sum(r["nombre_instances"] for r in rows) if kind == "objet" else None
        frequencies.append((
            name, kind, len(rows), round(100 * len(rows) / len(successful), 6), count,
            round(mean(shares), 6), round(median(shares), 6), round(max(shares), 6),
        ))
    frequencies.sort(key=lambda row: (-row[2], row[0]))
    _write_csv(destination / "photos_analysees.csv", PHOTO_COLUMNS, photos)
    _write_csv(destination / "categories_par_photo.csv", CATEGORY_COLUMNS, categories)
    _write_csv(destination / "frequence_categories.csv", FREQUENCY_COLUMNS, frequencies)
    summary = {
        "photos_demandees": limit,
        "photos_traitees": len(photos),
        "photos_analysees": len(successful),
        "photos_sans_detection": sum(p["statut"] == "aucune_detection" for p in successful),
        "echecs_dng": len(photos) - len(successful),
        "cadrages_natifs_libraw": len(successful),
        "categories_detectees": len(frequencies),
        "couples_photo_categorie": len(categories),
        "total_instances_objets": sum(p["nombre_instances"] for p in successful),
        "surface_etiquetee_moyenne_pct": round(100 * mean(p["part_image_etiquetee"] for p in successful), 3) if successful else None,
    }
    (destination / "bilan.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modele", type=Path, help="Dossier du checkpoint. Les poids officiels sont téléchargés au besoin.")
    parser.add_argument("--destination", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limite", type=int, default=5000)
    parser.add_argument("--processus", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2, help="Threads PyTorch par processus.")
    args = parser.parse_args()
    if args.processus < 1 or args.threads < 1:
        parser.error("Le nombre de processus et de threads doit être positif.")
    if not 1 <= args.limite <= 5000:
        parser.error("Le nombre de photos doit être compris entre 1 et 5 000.")
    if _exports_complets(args.destination, args.limite):
        print(f"Résultats existants réutilisés pour {args.limite} photos.")
        return
    args.destination.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    with closing(sqlite3.connect(args.destination / "mesures.sqlite3")) as db:
        _open_database(db)
        complete = _photos_deja_analysees(db, args.limite)
        if len(complete) == args.limite:
            _export(db, args.destination, args.limite)
            print(f"CSV réexportés depuis la base OneFormer pour {args.limite} photos.")
            return

        raw_paths = images._first_raw_paths(args.limite)
        settings = args.destination / "parametres.json"
        params = {
            "modele": "OneFormer Swin-Tiny · ADE20K", "poids": MODEL_ID,
            "revision": MODEL_REVISION, "sha256": MODEL_SHA256, "device": "cpu",
            "version_torch": version("torch"), "version_transformers": version("transformers"),
            "cote_long_px": LONG_EDGE, "seuil_confiance": CONFIDENCE, "seuil_masque": MASK_THRESHOLD,
            "seuil_recouvrement": OVERLAP_THRESHOLD,
        }
        if settings.exists():
            previous = json.loads(settings.read_text())
            for field in ("sha256", "cote_long_px", "seuil_confiance", "seuil_masque", "seuil_recouvrement"):
                if previous.get(field) != params[field]:
                    parser.error(f"Le dossier de destination contient des mesures avec un autre réglage ({field}).")
            params.update(previous)
        params["developpement_raw"] = images.RAW_DEVELOPMENT
        weights = args.modele.resolve() if args.modele else _telecharger_checkpoint(args.destination).resolve()
        digest = _sha256(weights / "pytorch_model.bin")
        vocabulary = _sha256(weights / "ade20k_panoptic.json")
        if digest != MODEL_SHA256 or vocabulary != LABELS_SHA256:
            parser.error(f"Les poids et les catégories doivent correspondre à {MODEL_ID} ({MODEL_REVISION}).")
        settings.write_text(json.dumps(params, ensure_ascii=False, indent=2) + "\n")
        tasks = [(number, path) for number, path in enumerate(raw_paths, 1) if number not in complete]
        print(f"{args.limite} photos demandées · {len(tasks)} à traiter · {args.processus} processus.", flush=True)
        with ProcessPoolExecutor(
            max_workers=args.processus, initializer=_load_labelling_model, initargs=(weights, args.threads),
        ) as pool:
            for completed_now, (photo, categories) in enumerate(pool.map(_analyse, tasks), 1):
                _save_photo(db, photo, categories)
                if completed_now == 1 or completed_now % 100 == 0 or completed_now == len(tasks):
                    _export(db, args.destination, args.limite)
                    print(f"{completed_now}/{len(tasks)} nouvelles photos · {monotonic() - started:.1f} s", flush=True)
        _export(db, args.destination, args.limite)


if __name__ == "__main__":
    main()

"""Téléchargement, développement et correction tonale des images du FiveK."""

import argparse
from http.client import HTTPException
import os
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

import imagecodecs
import numpy as np
import rawpy
import tifffile
from scipy.optimize import brentq

DATASET_DIR = Path(__file__).resolve().parents[1] / "DATASET"
RAW_DIR = DATASET_DIR / "fivek_dataset" / "raw_photos"
EXPERT_TIFF_DIR = Path(
    os.environ.get("FIVEK_TIFF_DIR", DATASET_DIR / "fivek_rendus_experts")
).expanduser()
EXPERTS = ("A", "B", "C", "D", "E")
MIT_FIVEK_IMAGES = "https://data.csail.mit.edu/graphics/fivek/img"
RAW_DEVELOPMENT = "libraw_cadrage_natif"

# Primaires sRGB et point blanc D65 avec une réponse linéaire, comme la sortie LibRaw.
linear_srgb_profile = imagecodecs.cms_profile(
    "rgb",
    whitepoint=(0.3127, 0.3290),
    primaries=(0.6400, 0.3300, 0.3000, 0.6000, 0.1500, 0.0600),
    gamma=1.0,
)
lab_profile = imagecodecs.cms_profile("lab4")
srgb_profile = imagecodecs.cms_profile("srgb")
RELATIVE_COLORIMETRIC = 1  # Intention de rendu ICC.


def orient_rgb(rgb, orientation):
    transformations = {
        1: lambda image: image,
        2: np.fliplr,
        3: lambda image: np.rot90(image, 2),
        4: np.flipud,
        5: lambda image: image.swapaxes(0, 1),
        6: lambda image: np.rot90(image, -1),
        7: lambda image: np.rot90(image, 2).swapaxes(0, 1),
        8: np.rot90,
    }
    return np.ascontiguousarray(transformations[orientation](rgb))


def read_full_dng(path):
    """Développe le DNG en conservant le cadre natif de LibRaw."""
    with tifffile.TiffFile(path) as dng:
        orientation = int(dng.pages[0].tags.valueof(274, 1))

    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            output_color=rawpy.ColorSpace.sRGB,
            gamma=(1, 1),
            output_bps=16,
            user_flip=0,
        )

    return orient_rgb(rgb, orientation), linear_srgb_profile


def read_full_expert_tiff(path):
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        rgb = page.asarray(maxworkers=2)
        profile = page.tags[34675].value
        orientation = int(page.tags.valueof(274, 1))
    if rgb.dtype != np.uint16 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"Image RGB 16 bits attendue pour {path.name}")
    return orient_rgb(rgb, orientation), profile


def to_lab(rgb, profile):
    return imagecodecs.cms_transform(
        rgb, profile, lab_profile, colorspace="rgb", outcolorspace="lab",
        outdtype=np.float32, intent=RELATIVE_COLORIMETRIC,
    )


def _normalized_lightness(lab):
    lightness = lab[..., 0] / 100
    # LittleCMS peut donner une erreur d'arrondi infime aux bornes noir/blanc.
    return np.clip(lightness, 0, 1, out=lightness)


def _measure_lab_lightness(lab):
    lightness = _normalized_lightness(lab)
    low, high = np.percentile(lightness, [5, 95])
    return float(lightness.mean(dtype=np.float64)), float(high - low)


def measure_lightness(rgb, profile):
    return _measure_lab_lightness(to_lab(rgb, profile))


def _mean_chroma(lab):
    return float(np.hypot(lab[..., 1], lab[..., 2]).mean(dtype=np.float64))


def image_for_display(rgb, profile):
    step = max(1, max(rgb.shape[:2]) // 1000)
    sampled = np.ascontiguousarray(rgb[::step, ::step])
    return imagecodecs.cms_transform(
        sampled, profile, srgb_profile, colorspace="rgb", outcolorspace="rgb",
        outdtype=np.uint8, intent=RELATIVE_COLORIMETRIC,
    )


def find_tone_parameters(original_lightness, target_brightness, target_contrast):
    counts, edges = np.histogram(original_lightness, bins=4096, range=(0, 1))
    populated = counts > 0
    centers = ((edges[:-1] + edges[1:]) / 2)[populated]
    weights = counts[populated] / counts.sum()
    percentiles = np.percentile(original_lightness, [5, 95])

    def offset_at_gain(gain):
        scaled = gain * centers

        def brightness_error(offset):
            mean = np.dot(weights, np.clip(scaled + offset, 0, 1))
            return float(mean - target_brightness)

        return brentq(brightness_error, -gain, 1)

    def contrast_error(gain):
        offset = offset_at_gain(gain)
        low, high = np.clip(gain * percentiles + offset, 0, 1)
        return float(high - low - target_contrast)

    # Gain borné pour éviter une transformation presque binaire.
    # Si la cible dépasse la plage atteignable, garder la borne la plus proche.
    max_gain = 16.0
    if contrast_error(max_gain) < 0:
        gain = max_gain
    else:
        gain = brentq(contrast_error, 0, max_gain, xtol=1e-7)
    return gain, offset_at_gain(gain)


def render_tone_adjustment(base_lab, lightness, gain, offset, *, chroma_gain=1.0):
    edited_lab = base_lab.copy()
    edited_lab[..., 0] = 100 * np.clip(gain * lightness + offset, 0, 1)
    if chroma_gain != 1.0:
        edited_lab[..., 1:] *= chroma_gain
    return imagecodecs.cms_transform(
        edited_lab, lab_profile, srgb_profile, colorspace="lab", outcolorspace="rgb",
        outdtype=np.uint16, intent=RELATIVE_COLORIMETRIC,
    )


def find_chroma_gain(base_lab, lightness, gain, offset, target_chroma, *,
                     max_gain=8.0, max_pixels=250_000):
    """Gain sur a* et b* qui donne le chroma moyen visé une fois l'image rendue en sRGB.

    Le rapport entre chroma visé et chroma de départ ne suffit pas : la conversion
    en sRGB ramène dans le gamut les couleurs trop saturées, et le chroma mesuré sur
    le rendu est alors plus faible que prévu. Le gain est cherché sur une grille
    régulière d'environ `max_pixels` pixels, puis s'applique à l'image entière.
    Si la cible dépasse ce que le gamut permet, le gain maximal est retenu.
    """
    step = max(1, int(np.ceil(np.sqrt(lightness.size / max_pixels))))
    sample_lab = np.ascontiguousarray(base_lab[::step, ::step])
    sample_lightness = np.ascontiguousarray(lightness[::step, ::step])

    def chroma_error(chroma_gain):
        rgb = render_tone_adjustment(
            sample_lab, sample_lightness, gain, offset, chroma_gain=chroma_gain,
        )
        return _mean_chroma(to_lab(rgb, srgb_profile)) - target_chroma

    if chroma_error(0.0) >= 0:
        return 0.0
    if chroma_error(max_gain) <= 0:
        return max_gain
    return brentq(chroma_error, 0.0, max_gain, xtol=1e-4)


def fit_tone_adjustment(base_lab, base_lightness, target_brightness, target_contrast):
    """Ajuste le gain et le décalage et produit une image sRGB 16 bits."""
    gain, offset = find_tone_parameters(base_lightness, target_brightness, target_contrast)
    rgb = render_tone_adjustment(base_lab, base_lightness, gain, offset)
    return rgb, gain, offset


def _comparison_panel(title, rgb, profile, lab, include_chroma):
    metrics = _measure_lab_lightness(lab)
    if include_chroma:
        metrics += (_mean_chroma(lab),)
    return title, image_for_display(rgb, profile), *metrics


def compare_photo_versions(photo_id, expert, *, download_if_missing=False, include_chroma=False):
    """Compare l'original, la retouche complète et les corrections Python."""
    if expert not in EXPERTS:
        raise ValueError("Choisir un expert parmi A, B, C, D et E.")

    candidates = list(RAW_DIR.rglob(f"a{photo_id:04d}-*.dng"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"Un seul DNG attendu pour la photo {photo_id:04d} dans {RAW_DIR}.")

    raw_path = candidates[0]
    expert_path = EXPERT_TIFF_DIR / expert / raw_path.with_suffix(".tif").name
    if download_if_missing and not _is_complete_expert_tiff(expert_path):
        print(f"Téléchargement du TIFF {expert}/{expert_path.name} depuis le MIT.")
        _download_expert_tiff(_expert_tiff_url(expert, expert_path.name), expert_path)
    if not expert_path.is_file():
        raise FileNotFoundError(f"TIFF de l'expert {expert} introuvable pour la photo {photo_id:04d} : {expert_path}")

    before_rgb, before_profile = read_full_dng(raw_path)
    expert_rgb, expert_profile = read_full_expert_tiff(expert_path)
    expert_panel = _comparison_panel(
        f"Retouche complète · expert {expert}",
        expert_rgb, expert_profile, to_lab(expert_rgb, expert_profile), include_chroma,
    )
    del expert_rgb
    base_lab = to_lab(before_rgb, before_profile)
    before_panel = _comparison_panel(
        "DNG développé sans retouche", before_rgb, before_profile, base_lab, include_chroma,
    )
    del before_rgb

    base_lightness = np.clip(base_lab[..., 0] / 100, 0, 1)
    corrected_rgb, gain, offset = fit_tone_adjustment(
        base_lab, base_lightness, *expert_panel[2:4],
    )
    tone_panel = _comparison_panel(
        "Luminosité et contraste seuls",
        corrected_rgb, srgb_profile, to_lab(corrected_rgb, srgb_profile), include_chroma,
    )
    del corrected_rgb
    panels = [before_panel, expert_panel, tone_panel]

    if include_chroma:
        base_chroma = before_panel[4]
        chroma_gain = expert_panel[4] / base_chroma if base_chroma > 1e-6 else 1.0
        corrected_rgb = render_tone_adjustment(
            base_lab, base_lightness, gain, offset, chroma_gain=chroma_gain,
        )
        panels.append(_comparison_panel(
            "Luminosité, contraste et chroma",
            corrected_rgb, srgb_profile, to_lab(corrected_rgb, srgb_profile), include_chroma,
        ))
    return panels


def _raw_paths(first, last):
    originals = {}
    for path in RAW_DIR.rglob("*.dng"):
        match = re.fullmatch(r"a(\d{4})-.+", path.stem)
        if match is None:
            continue
        photo_id = int(match[1])
        if not first <= photo_id <= last:
            continue
        if photo_id in originals:
            raise ValueError(f"Deux DNG portent le numéro {photo_id:04d} dans {RAW_DIR}.")
        originals[photo_id] = path
    return originals


def _first_raw_paths(limit):
    if not 1 <= limit <= 5000:
        raise ValueError("La limite doit être comprise entre 1 et 5 000 photos.")

    originals = _raw_paths(1, limit)
    ids = range(1, limit + 1)
    missing = [f"{photo_id:04d}" for photo_id in ids if photo_id not in originals]
    if missing:
        sample = ", ".join(missing[:5])
        raise FileNotFoundError(f"{len(missing)} DNG manquants dans {RAW_DIR}, dont {sample}.")
    return [originals[photo_id] for photo_id in ids]


def _is_complete_expert_tiff(path):
    """Vérifie les métadonnées et la présence des blocs de pixels sur disque."""
    try:
        size = path.stat().st_size
        with tifffile.TiffFile(path) as tiff:
            page = tiff.pages[0]
            return (
                page.bitspersample == 16
                and page.samplesperpixel == 3
                and 34675 in page.tags
                and bool(page.dataoffsets)
                and len(page.dataoffsets) == len(page.databytecounts)
                and all(
                    offset > 0 and count > 0 and offset + count <= size
                    for offset, count in zip(page.dataoffsets, page.databytecounts)
                )
            )
    except (OSError, ValueError, IndexError):
        return False


def _download_expert_tiff(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as output:
            partial = Path(output.name)
        try:
            with urlopen(url, timeout=30) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
                expected_bytes = response.headers.get("Content-Length")
            if expected_bytes is not None and partial.stat().st_size != int(expected_bytes):
                raise HTTPException("Le serveur a envoyé un fichier incomplet.")
            if not _is_complete_expert_tiff(partial):
                raise HTTPException("Le fichier reçu est incomplet ou invalide.")
            partial.replace(destination)
            return
        except (URLError, HTTPException, TimeoutError, ConnectionError) as error:
            if attempt == 2 or (isinstance(error, HTTPError) and error.code not in (408, 429, 500, 502, 503, 504)):
                raise RuntimeError(f"Échec du téléchargement de {url} : {error}") from error
        finally:
            partial.unlink(missing_ok=True)
        sleep(2 ** attempt)


def _expert_tiff_url(expert, filename):
    return f"{MIT_FIVEK_IMAGES}/tiff16_{expert.lower()}/{quote(filename)}"


def _chemin_affiche(chemin):
    """Chemin relatif au projet quand c’est possible, pour ne pas afficher le dossier personnel."""
    try:
        return Path(chemin).resolve().relative_to(DATASET_DIR.parent)
    except ValueError:
        return chemin


def download_expert_tiffs(limit, experts=EXPERTS, destination=EXPERT_TIFF_DIR, *, dry_run=False):
    """Récupère les TIFF du MIT pour les photos 0001 à limit et les experts choisis."""
    experts = tuple(dict.fromkeys(experts))
    if not experts or any(expert not in EXPERTS for expert in experts):
        raise ValueError("Choisir au moins un expert parmi A, B, C, D et E.")

    destination = Path(destination).expanduser()
    originals = _first_raw_paths(limit)
    pending = []
    for raw_path in originals:
        filename = raw_path.with_suffix(".tif").name
        for expert in experts:
            output = destination / expert / filename
            if not _is_complete_expert_tiff(output):
                pending.append((_expert_tiff_url(expert, filename), output))

    total = len(originals) * len(experts)
    print(f"{total} TIFF demandés · {total - len(pending)} déjà présents · {len(pending)} à télécharger.")
    print(f"Dossier de destination : {_chemin_affiche(destination)}")
    if dry_run:
        return

    for index, (url, output) in enumerate(pending, 1):
        print(f"[{index}/{len(pending)}] {output.parent.name}/{output.name}", flush=True)
        _download_expert_tiff(url, output)
    if pending:
        print(f"{len(pending)} TIFF téléchargés.")


def _main():
    parser = argparse.ArgumentParser(description="Récupérer les retouches officielles du MIT–Adobe FiveK.")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download-tiffs", help="Télécharger les TIFF des experts.")
    download.add_argument("--limit", required=True, type=int, help="Nombre de photos de départ, à partir de 0001.")
    download.add_argument("--experts", nargs="+", choices=EXPERTS, default=EXPERTS, help="Experts à récupérer, A à E par défaut.")
    download.add_argument("--destination", type=Path, default=EXPERT_TIFF_DIR, help="Dossier des TIFF.")
    download.add_argument("--dry-run", action="store_true", help="Afficher le nombre de fichiers sans les télécharger.")
    args = parser.parse_args()

    try:
        download_expert_tiffs(args.limit, args.experts, args.destination, dry_run=args.dry_run)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    _main()

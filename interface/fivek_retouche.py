"""Retouche automatique d’une nouvelle photo avec un modèle entraîné sur le FiveK.

Chaîne appliquée à une photo téléversée :

1. Lecture de l’image. Un RAW est développé avec les mêmes réglages LibRaw que le
   dataset. Un JPEG, PNG ou TIFF est lu avec son profil ICC, ou en sRGB par défaut.
2. Mesure en CIELAB de la luminosité, du contraste et du chroma. Les 35
   variables candidates sont calculées si le modèle les utilise.
3. Entrées OneFormer : calculées avec le checkpoint du projet si PyTorch et
   Transformers sont installés, sinon remplacées par la médiane du dataset.
4. Prédiction des trois écarts `delta_*` pour le style d’expert choisi.
5. Correction : gain et décalage de la clarté pour viser la luminosité et le
   contraste prédits, puis gain sur `a*` et `b*` pour viser le chroma prédit.
"""

from __future__ import annotations

import io
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

DOSSIER_CODE = Path(__file__).resolve().parents[1] / "creation_dataset"
if str(DOSSIER_CODE) not in sys.path:
    sys.path.insert(0, str(DOSSIER_CODE))

import imagecodecs  # noqa: E402
import rawpy  # noqa: E402
import tifffile  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

import fivek_images as images  # noqa: E402
from fivek_features import FEATURE_COLUMNS, measure_features  # noqa: E402


EXTENSIONS_RAW = ("dng", "cr2", "cr3", "nef", "arw", "orf", "rw2", "raf", "pef", "srw")
EXTENSIONS_IMAGE = ("jpg", "jpeg", "png", "tif", "tiff", "webp")
# Bornes des cibles pour garder une correction tonale réalisable.
BORNES_CLARTE = (0.02, 0.98)


@dataclass
class PhotoChargee:
    rgb: np.ndarray
    profil: bytes
    nom: str


@dataclass
class PhotoMesuree:
    photo: PhotoChargee
    lab: np.ndarray
    clarte: np.ndarray
    entrees: dict


# ---------------------------------------------------------------- Lecture
def _extension(nom: str) -> str:
    return Path(nom).suffix.lower().lstrip(".")


def _lire_raw(contenu: bytes, nom: str) -> PhotoChargee:
    with NamedTemporaryFile(suffix=Path(nom).suffix, delete=False) as fichier:
        fichier.write(contenu)
        chemin = Path(fichier.name)
    try:
        if _extension(nom) == "dng":
            rgb, profil = images.read_full_dng(chemin)
        else:
            # Hors DNG, LibRaw applique lui-même l’orientation de l’appareil.
            with rawpy.imread(str(chemin)) as raw:
                rgb = raw.postprocess(
                    use_camera_wb=True, no_auto_bright=True, output_color=rawpy.ColorSpace.sRGB,
                    gamma=(1, 1), output_bps=16,
                )
            profil = images.linear_srgb_profile
    finally:
        chemin.unlink(missing_ok=True)
    return PhotoChargee(rgb, profil, nom)


def _lire_tiff(contenu: bytes, nom: str) -> PhotoChargee | None:
    with tifffile.TiffFile(io.BytesIO(contenu)) as tif:
        page = tif.pages[0]
        rgb = page.asarray()
        if rgb.ndim != 3 or rgb.shape[-1] < 3 or rgb.dtype not in (np.uint8, np.uint16):
            return None
        profil = page.tags[34675].value if 34675 in page.tags else images.srgb_profile
        orientation = int(page.tags.valueof(274, 1))
    rgb = images.orient_rgb(np.ascontiguousarray(rgb[..., :3]), orientation)
    return PhotoChargee(rgb, profil, nom)


def _lire_image(contenu: bytes, nom: str) -> PhotoChargee:
    if _extension(nom) in ("tif", "tiff"):
        try:
            photo = _lire_tiff(contenu, nom)
        except (ValueError, KeyError, tifffile.TiffFileError):
            photo = None
        if photo is not None:
            return photo
    image = Image.open(io.BytesIO(contenu))
    image = ImageOps.exif_transpose(image)
    profil = image.info.get("icc_profile") if image.mode == "RGB" else None
    rgb = np.asarray(image.convert("RGB"))
    return PhotoChargee(np.ascontiguousarray(rgb), profil or images.srgb_profile, nom)


def lire_photo(contenu: bytes, nom: str) -> PhotoChargee:
    """Décode une photo téléversée en RGB avec son profil colorimétrique."""
    extension = _extension(nom)
    if extension in EXTENSIONS_RAW:
        return _lire_raw(contenu, nom)
    if extension in EXTENSIONS_IMAGE:
        return _lire_image(contenu, nom)
    raise ValueError(f"Format non pris en charge : .{extension}")


# ---------------------------------------------------------------- Mesures
def mesurer_photo(photo: PhotoChargee, *, avec_variables=True) -> PhotoMesuree:
    """Mesure la photo sur tous ses pixels."""
    lab = images.to_lab(photo.rgb, photo.profil)
    clarte = images._normalized_lightness(lab)
    luminosite, contraste = images._measure_lab_lightness(lab)
    chroma = images._mean_chroma(lab)
    hauteur, largeur = photo.rgb.shape[:2]
    entrees = {
        "luminosite_base": luminosite, "contraste_base": contraste, "chroma_base": chroma,
        "largeur_base": float(largeur), "hauteur_base": float(hauteur),
    }
    if avec_variables:
        entrees.update(zip(FEATURE_COLUMNS, measure_features(lab)))
    return PhotoMesuree(photo, lab, clarte, entrees)


def apercu_srgb(rgb: np.ndarray, profil) -> np.ndarray:
    """Image sRGB 8 bits réduite à environ 1 000 pixels, pour l’affichage."""
    return images.image_for_display(rgb, profil)


# ---------------------------------------------------------------- OneFormer
def oneformer_installe() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


class _Pret:
    """Imite le `Future` attendu par `fivek_oneformer._analyse`."""

    def __init__(self, valeur):
        self.valeur = valeur

    def result(self):
        return self.valeur


def mesurer_oneformer(photo: PhotoChargee, categories: list[dict], seuil: float) -> dict:
    """Mesure les colonnes `nb_*` et `pourcentage_*` décrites par le schéma JSON.

    Reprend le checkpoint, la taille d’entrée et les seuils du notebook 03, puis la
    règle du notebook 04 : une catégorie est retenue si son score maximal dépasse
    strictement `seuil`.
    """
    import fivek_oneformer as oneformer

    if not hasattr(oneformer, "model"):
        poids = oneformer._telecharger_checkpoint(oneformer.DEFAULT_OUTPUT)
        oneformer._load_labelling_model(poids, threads=4)

    srgb = imagecodecs.cms_transform(
        photo.rgb, photo.profil, images.srgb_profile, colorspace="rgb", outcolorspace="rgb",
        outdtype=np.uint8, intent=images.RELATIVE_COLORIMETRIC,
    )
    image = Image.fromarray(srgb)
    image.thumbnail((oneformer.LONG_EDGE, oneformer.LONG_EDGE), Image.Resampling.LANCZOS)
    _, lignes = oneformer._analyse((0, Path(photo.nom)), _Pret((image, "televersement")))

    detections = {
        ligne[2]: {"instances": ligne[5], "pourcentage": ligne[9], "score": ligne[10]}
        for ligne in lignes
    }
    valeurs = {}
    for categorie in categories:
        trouvee = detections.get(categorie["categorie"])
        retenue = trouvee is not None and trouvee["score"] > seuil
        if categorie.get("mode_comptage") == "instances":
            nombre = (trouvee["instances"] or 0) if retenue else 0
        else:
            nombre = int(retenue)
        valeurs[categorie["colonne_nombre"]] = float(nombre)
        valeurs[categorie["colonne_pourcentage_image"]] = float(trouvee["pourcentage"]) if retenue else 0.0
    return valeurs


# ---------------------------------------------------------------- Prédiction
def completer_entrees(mesures: dict, entrees: list[str], medianes: dict) -> pd.Series:
    """Ordonne les entrées et complète les mesures OneFormer indisponibles."""
    valeurs = {colonne: mesures[colonne] if colonne in mesures else medianes[colonne] for colonne in entrees}
    return pd.Series(valeurs, dtype=float)


def predire_deltas(modele, entrees: pd.Series, experts: list[str | None], cibles: list[str]) -> pd.DataFrame:
    """Une ligne de prédiction par expert, colonnes dans l’ordre de `cibles`."""
    X = pd.DataFrame([entrees.to_dict()] * len(experts))
    X.insert(0, "expert", experts)
    predit = np.asarray(modele.predict(X), dtype=float)
    return pd.DataFrame(predit, index=pd.Index(experts, name="expert"), columns=cibles)


# ---------------------------------------------------------------- Correction
def appliquer_retouche(mesuree: PhotoMesuree, deltas: dict) -> np.ndarray:
    """Applique les écarts prédits et retourne le rendu sRGB 16 bits.

    `deltas` contient `delta_luminosite`, `delta_contraste` et `delta_chroma`.
    """
    base = mesuree.entrees
    luminosite = float(np.clip(base["luminosite_base"] + deltas["delta_luminosite"], *BORNES_CLARTE))
    contraste = float(np.clip(base["contraste_base"] + deltas["delta_contraste"], *BORNES_CLARTE))
    chroma = float(max(0.0, base["chroma_base"] + deltas["delta_chroma"]))
    gain, decalage = images.find_tone_parameters(mesuree.clarte, luminosite, contraste)
    gain_chroma = chroma / base["chroma_base"] if base["chroma_base"] > 1e-6 else 1.0
    return images.render_tone_adjustment(
        mesuree.lab, mesuree.clarte, gain, decalage, chroma_gain=gain_chroma,
    )


def encoder_jpeg(rgb16: np.ndarray, qualite: int = 95) -> bytes:
    rgb8 = (rgb16.astype(np.float32) / 257).round().astype(np.uint8)
    tampon = io.BytesIO()
    Image.fromarray(rgb8).save(tampon, format="JPEG", quality=qualite, icc_profile=images.srgb_profile)
    return tampon.getvalue()

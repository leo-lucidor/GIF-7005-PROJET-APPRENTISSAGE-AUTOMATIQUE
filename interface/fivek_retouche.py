"""Retouche automatique d’une nouvelle photo avec un modèle entraîné sur le FiveK.

Chaîne appliquée à une photo téléversée :

1. Lecture de la photo, toujours à partir d’un fichier RAW. Un RAW est développé
   avec les mêmes réglages LibRaw que le dataset. Une image déjà développée
   (JPEG, PNG, HEIC, WebP, TIFF : photo de téléphone par exemple) est d’abord
   convertie en DNG linéaire (`convertir_en_dng`) : profil ICC et orientation
   EXIF appliqués, courbe de tonalité retirée, pixels écrits en sRGB linéaire
   16 bits avec une matrice couleur neutre. Ce DNG passe ensuite par exactement
   la même lecture LibRaw que les DNG du FiveK. La conversion ne recrée pas les
   données du capteur : la qualité reste celle de la photo d’origine.
2. Calcul des 40 mesures d’image à partir du rendu du fichier importé.
3. Calcul des variables OneFormer retenues dans le notebook 03 avec le
   même checkpoint et la même préparation d’image.
4. Prédiction des trois écarts `delta_*` pour le style d’expert choisi.
5. Correction : gain et décalage de la clarté pour viser la luminosité et le
   contraste prédits, puis gain sur `a*` et `b*` choisi pour que le chroma
   mesuré après conversion en sRGB atteigne le chroma prédit.
"""

from __future__ import annotations

import io
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import numpy as np
import pandas as pd

DOSSIER_CODE = Path(__file__).resolve().parents[1] / "creation_dataset"
if str(DOSSIER_CODE) not in sys.path:
    sys.path.insert(0, str(DOSSIER_CODE))

import imagecodecs  # noqa: E402
import rawpy  # noqa: E402
import tifffile  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

try:  # Photos HEIC/HEIF des iPhone.
    from pillow_heif import register_heif_opener  # noqa: E402
    register_heif_opener()
except ImportError:  # pragma: no cover - dépendance facultative
    pass

import fivek_images as images  # noqa: E402
import fivek_oneformer as oneformer  # noqa: E402
from fivek_features import FEATURE_COLUMNS, measure_features  # noqa: E402


EXTENSIONS_RAW = ("dng", "cr2", "cr3", "nef", "arw", "orf", "rw2", "raf", "pef", "srw")
EXTENSIONS_IMAGE = ("jpg", "jpeg", "png", "heic", "heif", "webp", "tif", "tiff")
EXTENSIONS = EXTENSIONS_RAW + EXTENSIONS_IMAGE
# Les photos de téléphone dépassent souvent 40 Mpx : on les ramène à la taille
# des RAW du FiveK avant conversion pour garder un temps de calcul raisonnable.
COTE_MAX_IMAGE = 6000
# XYZ (D65) vers sRGB linéaire, IEC 61966-2-1. Écrite comme ColorMatrix1 du DNG,
# elle fait de la conversion couleur de LibRaw une identité : les pixels du DNG
# ressortent tels quels en sRGB linéaire.
_XYZ_VERS_SRGB = (
    (3.2404542, -1.5371385, -0.4985314),
    (-0.9692660, 1.8760108, 0.0415560),
    (0.0556434, -0.2040259, 1.0572252),
)
# Bornes des cibles pour garder une correction tonale réalisable.
BORNES_CLARTE = (0.02, 0.98)
_verrou_oneformer = Lock()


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


def _decoder_image(contenu: bytes) -> tuple[np.ndarray, bytes]:
    """Décode une image déjà développée (JPEG, PNG, HEIC…) en RGB 16 bits + profil ICC."""
    with Image.open(io.BytesIO(contenu)) as image:
        image.load()
        profil = image.info.get("icc_profile") or images.srgb_profile
        image = ImageOps.exif_transpose(image)
        if max(image.size) > COTE_MAX_IMAGE:
            image.thumbnail((COTE_MAX_IMAGE, COTE_MAX_IMAGE), Image.Resampling.LANCZOS)
        if image.mode in ("I;16", "I;16B", "I;16L", "I"):
            gris = np.asarray(image, dtype=np.float64)
            gris = np.clip(gris if gris.max() > 255 else gris * 257, 0, 65535).astype(np.uint16)
            rgb = np.repeat(gris[..., None], 3, axis=2)
            profil = images.srgb_profile
        else:
            if image.mode != "RGB":
                # Transparence posée sur du blanc ; niveaux de gris, CMJN… vers RGB.
                if "A" in image.getbands() or "transparency" in image.info:
                    fond = Image.new("RGBA", image.size, (255, 255, 255, 255))
                    image = Image.alpha_composite(fond, image.convert("RGBA"))
                if image.mode == "CMYK":
                    profil = images.srgb_profile  # Profil CMJN inutilisable après conversion.
                image = image.convert("RGB")
            rgb = np.asarray(image, dtype=np.uint16) * 257
    rgb = np.ascontiguousarray(rgb)
    try:
        # Vérifie que le profil embarqué est un profil RGB exploitable.
        imagecodecs.cms_transform(
            rgb[:1, :1], profil, images.srgb_profile, colorspace="rgb", outcolorspace="rgb",
        )
    except (imagecodecs.CmsError, ValueError, TypeError):
        profil = images.srgb_profile
    return rgb, profil


def ecrire_dng(rgb: np.ndarray, profil) -> bytes:
    """Écrit une image RGB dans un DNG linéaire (LinearRaw) lisible par LibRaw.

    Les pixels sont convertis en sRGB linéaire 16 bits, sans courbe de tonalité,
    avec une balance des blancs neutre et la matrice `_XYZ_VERS_SRGB`.
    """
    lineaire = imagecodecs.cms_transform(
        np.ascontiguousarray(rgb), profil, images.linear_srgb_profile,
        colorspace="rgb", outcolorspace="rgb", outdtype=np.uint16,
        intent=images.RELATIVE_COLORIMETRIC,
    )
    matrice = [x for ligne in _XYZ_VERS_SRGB for v in ligne for x in (round(v * 10**6), 10**6)]
    balises = [
        (50706, "B", 4, (1, 4, 0, 0), True),          # DNGVersion
        (50707, "B", 4, (1, 1, 0, 0), True),          # DNGBackwardVersion
        (50708, "s", 0, "Retouche FiveK (conversion)", True),  # UniqueCameraModel
        (50721, "2i", 9, matrice, True),              # ColorMatrix1
        (50778, "H", 1, 21, True),                    # CalibrationIlluminant1 = D65
        (50728, "2I", 3, (1, 1, 1, 1, 1, 1), True),   # AsShotNeutral : blancs neutres
        (50717, "I", 1, 65535, True),                 # WhiteLevel
        (274, "H", 1, 1, True),                       # Orientation : déjà appliquée
    ]
    tampon = io.BytesIO()
    tifffile.imwrite(
        tampon, lineaire, photometric=34892, planarconfig="contig", subfiletype=0,
        extratags=balises,
    )
    return tampon.getvalue()


def convertir_en_dng(contenu: bytes) -> bytes:
    """Convertit une image déjà développée (JPEG, PNG, HEIC…) en DNG linéaire."""
    return ecrire_dng(*_decoder_image(contenu))


def est_raw(nom: str) -> bool:
    return _extension(nom) in EXTENSIONS_RAW


def lire_photo(contenu: bytes, nom: str) -> PhotoChargee:
    """Développe la photo téléversée en RGB linéaire, toujours à partir d’un RAW.

    Une image déjà développée est d’abord convertie en DNG, puis lue comme un DNG du FiveK.
    """
    extension = _extension(nom)
    if extension in EXTENSIONS_RAW:
        return _lire_raw(contenu, nom)
    if extension in EXTENSIONS_IMAGE:
        photo = _lire_raw(convertir_en_dng(contenu), f"{Path(nom).stem}.dng")
        photo.nom = nom
        return photo
    raise ValueError(
        f"Format non pris en charge : .{extension}. Formats acceptés : "
        f"{', '.join(e.upper() for e in EXTENSIONS)}."
    )


# ---------------------------------------------------------------- Mesures
def mesurer_photo(photo: PhotoChargee) -> PhotoMesuree:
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
    entrees.update(zip(FEATURE_COLUMNS, measure_features(lab)))
    return PhotoMesuree(photo, lab, clarte, entrees)


def apercu_srgb(rgb: np.ndarray, profil) -> np.ndarray:
    """Image sRGB 8 bits réduite à environ 1 000 pixels, pour l’affichage."""
    return images.image_for_display(rgb, profil)


# ---------------------------------------------------------------- OneFormer
def mesurer_oneformer(photo: PhotoChargee, selection: dict) -> dict:
    """Mesure les colonnes `nb_*` et `pourcentage_*` retenues dans le notebook 03.

    Reprend le checkpoint, la taille d’entrée et les seuils du notebook 03, puis la
    règle du notebook 04 : une catégorie est retenue si son score maximal dépasse
    strictement le seuil de la sélection.
    """
    image = oneformer.preparer_image(photo.rgb, photo.profil)
    with _verrou_oneformer:
        if not hasattr(oneformer, "model"):
            poids = oneformer._telecharger_checkpoint(oneformer.DEFAULT_OUTPUT)
            oneformer._load_labelling_model(poids, threads=4)
        _, lignes = oneformer.analyser_image(image, 0, Path(photo.nom).stem, "televersement")

    detections = {
        ligne[2]: {"instances": ligne[5], "pourcentage": ligne[9], "score": ligne[10]}
        for ligne in lignes
    }
    valeurs = {}
    seuil = selection["seuil_score_max_strict"]
    for categorie in selection["categories"]:
        trouvee = detections.get(categorie["categorie"])
        retenue = trouvee is not None and trouvee["score"] > seuil
        if categorie["mode_comptage"] == "instances":
            nombre = trouvee["instances"] if retenue else 0
        else:
            nombre = int(retenue)
        valeurs[categorie["colonne_nombre"]] = float(nombre)
        valeurs[categorie["colonne_pourcentage_image"]] = float(trouvee["pourcentage"]) if retenue else 0.0
    return valeurs


# ---------------------------------------------------------------- Prédiction
def selectionner_entrees(mesures: dict, entrees: list[str]) -> pd.Series:
    """Fournit au modèle les mesures demandées, dans l’ordre de sa fiche."""
    absentes = [nom for nom in entrees if nom not in mesures]
    if absentes:
        raise ValueError(f"Variables absentes de la sélection du projet ({', '.join(absentes)}).")
    return pd.Series({nom: mesures[nom] for nom in entrees}, dtype=float)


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
    # Le rapport des chromas ne suffit pas : la conversion en sRGB ramène dans le
    # gamut les couleurs trop saturées et le chroma obtenu serait trop faible.
    gain_chroma = images.find_chroma_gain(mesuree.lab, mesuree.clarte, gain, decalage, chroma)
    return images.render_tone_adjustment(
        mesuree.lab, mesuree.clarte, gain, decalage, chroma_gain=gain_chroma,
    )


def encoder_dng(rgb16: np.ndarray) -> bytes:
    """DNG linéaire du rendu retouché (sRGB 16 bits)."""
    return ecrire_dng(rgb16, images.srgb_profile)


def encoder_jpeg(rgb16: np.ndarray, qualite: int = 95) -> bytes:
    rgb8 = (rgb16.astype(np.float32) / 257).round().astype(np.uint8)
    tampon = io.BytesIO()
    Image.fromarray(rgb8).save(tampon, format="JPEG", quality=qualite, icc_profile=images.srgb_profile)
    return tampon.getvalue()

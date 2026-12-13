"""Retouche d’une photo avec un modèle FiveK entraîné à l’avance."""

from base64 import b64encode
from io import BytesIO
from pathlib import Path
import sys
from zipfile import BadZipFile

from PIL import Image
import streamlit as st
from streamlit.components.v1 import declare_component

import fivek_retouche as retouche

racine = Path(__file__).resolve().parents[1]
if str(racine) not in sys.path:
    sys.path.insert(0, str(racine))

from modeles.catalogue import charger_modele, lister_modeles


comparateur = declare_component("comparateur", path=str(Path(__file__).with_name("comparateur")))


def image_apercu(rgb):
    """Encode un aperçu JPEG à transmettre au comparateur."""
    tampon = BytesIO()
    Image.fromarray(rgb).save(tampon, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + b64encode(tampon.getvalue()).decode("ascii")


@st.cache_resource(show_spinner="Chargement du modèle…")
def modele_enregistre(chemin, date_modification):
    # La date invalide le cache si un nouvel entraînement remplace le fichier.
    return charger_modele(chemin)


@st.cache_resource(show_spinner="Lecture de la photo…", max_entries=3)
def photo_mesuree(contenu, nom):
    return retouche.mesurer_photo(retouche.lire_photo(contenu, nom))


@st.cache_data(show_spinner="Analyse de la scène…", max_entries=3)
def mesurer_scene(contenu, nom, _photo, selection):
    return retouche.mesurer_oneformer(_photo, selection)


@st.cache_data(show_spinner="Application de la retouche…", max_entries=3)
def retoucher_photo(contenu, nom, _mesuree, deltas):
    rgb = retouche.appliquer_retouche(_mesuree, dict(deltas))
    apercu = retouche.apercu_srgb(rgb, retouche.images.srgb_profile)
    return image_apercu(apercu), retouche.encoder_jpeg(rgb), retouche.encoder_dng(rgb)


st.set_page_config(page_title="Retouche FiveK", layout="wide")
st.html(Path(__file__).with_name("style.css"))

with st.container(key="introduction-photo"):
    st.title("Retouche FiveK", anchor=False)
    st.markdown("Ajustez automatiquement la luminosité, le contraste et les couleurs.")

try:
    catalogue = lister_modeles()
    if not catalogue:
        st.info("Exécute un notebook d’entraînement dans `modeles/` pour publier un modèle.")
        st.stop()
except (OSError, ValueError, BadZipFile, KeyError) as erreur:
    st.error(f"Impossible de charger le modèle. {erreur}")
    st.stop()

with st.container(key="depot-photo"):
    fichier = st.file_uploader(
        "Photo à retoucher (RAW, JPEG, PNG, HEIC…)",
        type=list(retouche.EXTENSIONS),
        label_visibility="collapsed",
        key="photo",
    )

with st.container(key="reglages-photo"):
    colonne_modele, colonne_expert = st.columns(2)
    chemin = colonne_modele.selectbox("Modèle", list(catalogue), format_func=catalogue.__getitem__)
    try:
        modele, fiche = modele_enregistre(str(chemin), chemin.stat().st_mtime_ns)
    except (OSError, ValueError, BadZipFile, KeyError) as erreur:
        st.error(f"Impossible de charger le modèle. {erreur}")
        st.stop()
    experts = fiche["experts"]
    expert = None
    if experts:
        expert = colonne_expert.selectbox(
            "Expert", experts, index=experts.index("C") if "C" in experts else 0,
        )

if fichier is None:
    st.stop()

contenu, nom = fichier.getvalue(), fichier.name
try:
    mesuree = photo_mesuree(contenu, nom)
except (OSError, ValueError, retouche.rawpy.LibRawError, retouche.imagecodecs.CmsError) as erreur:
    st.error(f"Impossible de lire la photo. {erreur}")
    st.stop()

if not retouche.est_raw(nom):
    st.info(
        "Photo convertie en RAW (DNG linéaire) avant l’analyse, comme les photos du dataset. "
        "La conversion ne recrée pas les données du capteur : pour le meilleur résultat, "
        "importez directement un fichier RAW.",
        icon=":material/info:",
    )

try:
    selection = retouche.oneformer.charger_selection()
    mesures = {**mesuree.entrees, **mesurer_scene(contenu, nom, mesuree.photo, selection)}
except (ImportError, OSError, ValueError, RuntimeError, KeyError, retouche.imagecodecs.CmsError) as erreur:
    st.error(f"Impossible d’analyser la scène avec OneFormer. {erreur}")
    st.stop()

try:
    entrees_photo = retouche.selectionner_entrees(mesures, fiche["entrees"])
    prediction = retouche.predire_deltas(modele, entrees_photo, [expert], fiche["cibles"]).iloc[0]
    apres, jpeg, dng = retoucher_photo(contenu, nom, mesuree, tuple(prediction.items()))
except (KeyError, ValueError, RuntimeError) as erreur:
    st.error(f"Impossible d’appliquer la retouche. {erreur}")
    st.stop()

avant = retouche.apercu_srgb(mesuree.photo.rgb, mesuree.photo.profil)
hauteur, largeur = avant.shape[:2]
with st.container(key="resultat-photo"):
    titre, action_jpeg, action_dng = st.columns([2, 1, 1], vertical_alignment="center")
    titre.header("Résultat", anchor=False)
    action_jpeg.download_button(
        "JPEG", jpeg, file_name=f"{Path(nom).stem}_retouche.jpg",
        mime="image/jpeg", type="primary", icon=":material/download:", on_click="ignore",
        width="stretch",
    )
    action_dng.download_button(
        "RAW (DNG)", dng, file_name=f"{Path(nom).stem}_retouche.dng",
        mime="image/x-adobe-dng", icon=":material/download:", on_click="ignore",
        width="stretch",
    )
    comparateur(
        avant=image_apercu(avant),
        apres=apres,
        ratio=largeur / hauteur,
        key=f"comparaison-{fichier.file_id}",
    )

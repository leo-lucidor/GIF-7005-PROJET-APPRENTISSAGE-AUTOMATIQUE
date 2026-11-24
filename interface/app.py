"""Retouche d’une photo avec un modèle FiveK entraîné à l’avance."""

from pathlib import Path
import sys
from zipfile import BadZipFile

import streamlit as st

import fivek_retouche as retouche

racine = Path(__file__).resolve().parents[1]
if str(racine) not in sys.path:
    sys.path.insert(0, str(racine))

from modeles.catalogue import charger_modele, lister_modeles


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
    return apercu, retouche.encoder_jpeg(rgb)


st.set_page_config(page_title="Retouche FiveK", layout="wide")
st.title("Retouche FiveK")

try:
    catalogue = lister_modeles()
    if not catalogue:
        st.info("Exécute un notebook d’entraînement dans `modeles/` pour publier un modèle.")
        st.stop()
    colonne_modele, colonne_expert = st.columns(2)
    chemin = colonne_modele.selectbox("Modèle", list(catalogue), format_func=catalogue.__getitem__)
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
fichier = st.file_uploader(
    "Dépose ta photo", type=[*retouche.EXTENSIONS_RAW, *retouche.EXTENSIONS_IMAGE],
)
if fichier is None:
    st.stop()

contenu, nom = fichier.getvalue(), fichier.name
try:
    mesuree = photo_mesuree(contenu, nom)
except (OSError, ValueError, retouche.rawpy.LibRawError, retouche.imagecodecs.CmsError) as erreur:
    st.error(f"Impossible de lire la photo. {erreur}")
    st.stop()

try:
    selection = retouche.oneformer.charger_selection()
    mesures = {**mesuree.entrees, **mesurer_scene(contenu, nom, mesuree.photo, selection)}
except (ImportError, OSError, ValueError, RuntimeError, KeyError, retouche.imagecodecs.CmsError) as erreur:
    st.error(f"Impossible d’analyser la scène avec OneFormer. {erreur}")
    st.stop()

try:
    entrees_photo = retouche.selectionner_entrees(mesures, fiche["entrees"])
    prediction = retouche.predire_deltas(modele, entrees_photo, [expert], fiche["cibles"]).iloc[0]
    apres, jpeg = retoucher_photo(contenu, nom, mesuree, tuple(prediction.items()))
except (KeyError, ValueError, RuntimeError) as erreur:
    st.error(f"Impossible d’appliquer la retouche. {erreur}")
    st.stop()

avant = retouche.apercu_srgb(mesuree.photo.rgb, mesuree.photo.profil)
colonne_avant, colonne_apres = st.columns(2)
colonne_avant.image(avant, caption="Avant", width="stretch")
colonne_apres.image(apres, caption="Après", width="stretch")
st.download_button(
    "Télécharger la photo retouchée", jpeg, file_name=f"{Path(nom).stem}_retouche.jpg",
    mime="image/jpeg", type="primary", on_click="ignore",
)

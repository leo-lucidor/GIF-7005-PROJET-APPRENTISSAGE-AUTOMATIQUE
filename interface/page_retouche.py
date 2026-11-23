"""Page d’accueil : retouche d’une photo par glisser-déposer.

Les réglages par défaut sont ceux du dataset FiveK : le CSV final du notebook 04,
son schéma JSON et le modèle ridge sur toutes les entrées, entraîné sur les
25 000 paires photo–expert.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

import fivek_retouche as retouche
from fivek_evaluation import DOSSIER_FINAL, charger_dataset, lister_datasets
from fivek_modeles import MODELES, creer_modele


DATASET_PAR_DEFAUT = "fivek_0001_5000_oneformer_top10_seuil0p5.csv"
MODELE_PAR_DEFAUT = "Ridge · toutes les entrées + expert"
STYLES = {
    "Moyenne des 5 experts": None,
    "Expert A": "A", "Expert B": "B", "Expert C": "C", "Expert D": "D", "Expert E": "E",
}
STYLE_PAR_DEFAUT = "Expert C"


@st.cache_resource(show_spinner="Chargement du dataset FiveK…")
def dataset(chemin: str):
    return charger_dataset(chemin)


@st.cache_resource(show_spinner="Entraînement du modèle sur le dataset FiveK…")
def modele_entraine(chemin: str, nom_modele: str):
    ds = dataset(chemin)
    X = ds.donnees[["expert", *ds.entrees]]
    return creer_modele(nom_modele).fit(X, ds.donnees[ds.cibles])


@st.cache_resource(show_spinner="Lecture et mesure de la photo…", max_entries=3)
def photo_mesuree(contenu: bytes, nom: str):
    return retouche.mesurer_photo(retouche.lire_photo(contenu, nom))


@st.cache_data(show_spinner="Analyse de la scène…", max_entries=3)
def mesures_oneformer(contenu: bytes, nom: str, _photo, categories_json: str, seuil: float):
    return retouche.mesurer_oneformer(_photo, json.loads(categories_json), seuil)


@st.cache_resource(show_spinner="Application de la retouche…", max_entries=3)
def photo_retouchee(contenu: bytes, nom: str, _mesuree, deltas: tuple):
    resultat = retouche.appliquer_retouche(_mesuree, dict(deltas))
    return (
        resultat,
        retouche.apercu_srgb(resultat.rgb, retouche.images.srgb_profile),
        retouche.encoder_jpeg(resultat.rgb),
        retouche.encoder_tiff16(resultat.rgb),
    )


# ---------------------------------------------------------------- Réglages FiveK
datasets = lister_datasets()
noms = [p.name for p in datasets]
st.title("📷 Retouche automatique")
st.markdown(
    "Dépose une photo non retouchée : elle est corrigée en luminosité, contraste et couleurs "
    "dans le style des retoucheurs du FiveK."
)
if not datasets:
    st.error(
        f"Le dataset FiveK est introuvable. Placer `{DATASET_PAR_DEFAUT}` et son JSON dans "
        f"`{DOSSIER_FINAL.relative_to(DOSSIER_FINAL.parents[1])}`."
    )
    st.stop()

with st.expander("⚙️ Réglages avancés"):
    colonne_dataset, colonne_modele = st.columns(2)
    chemin = colonne_dataset.selectbox(
        "Dataset d’entraînement", datasets, format_func=lambda p: p.name,
        index=noms.index(DATASET_PAR_DEFAUT) if DATASET_PAR_DEFAUT in noms else 0,
    )
    nom_modele = colonne_modele.selectbox(
        "Modèle", list(MODELES),
        index=list(MODELES).index(MODELE_PAR_DEFAUT) if MODELE_PAR_DEFAUT in MODELES else 0,
    )

try:
    ds = dataset(str(chemin))
except Exception as erreur:
    st.error(f"Impossible de charger le dataset : {erreur}")
    st.stop()
if list(ds.cibles) != list(retouche.CIBLES_PAR_MESURE.values()):
    st.error(f"Le dataset doit avoir les cibles {list(retouche.CIBLES_PAR_MESURE.values())}.")
    st.stop()

categories = ds.schema.get("categories") or []
oneformer = bool(categories) and retouche.oneformer_installe()

# ---------------------------------------------------------------- Dépôt de la photo
fichier = st.file_uploader(
    "Glisse ta photo ici",
    type=[*retouche.EXTENSIONS_RAW, *retouche.EXTENSIONS_IMAGE],
    help="RAW (DNG, CR2, NEF, ARW…) de préférence pour un résultat fidèle, ou JPEG, PNG, TIFF.",
)
style = st.pills("Style de retouche", list(STYLES), default=STYLE_PAR_DEFAUT) or STYLE_PAR_DEFAUT

if fichier is None:
    st.stop()

contenu, nom = fichier.getvalue(), fichier.name
try:
    mesuree = photo_mesuree(contenu, nom)
except Exception as erreur:
    st.error(f"Impossible de lire cette photo : {erreur}")
    st.stop()

mesures = dict(mesuree.entrees)
if oneformer:
    try:
        mesures.update(mesures_oneformer(
            contenu, nom, mesuree.photo, json.dumps(categories),
            float(ds.schema.get("seuil_score_max_strict", 0.5)),
        ))
    except Exception as erreur:
        st.warning(f"Analyse de la scène indisponible ({erreur}). Valeurs médianes du dataset utilisées.")
entrees_photo, imputees = retouche.completer_entrees(mesures, ds.entrees, ds.donnees)

experts = sorted(ds.donnees["expert"].unique())
par_expert = retouche.predire_deltas(modele_entraine(str(chemin), nom_modele), entrees_photo, experts, ds.cibles)
expert = STYLES[style]
deltas = par_expert.mean() if expert is None else par_expert.loc[expert]
resultat, apres, jpeg, tiff = photo_retouchee(contenu, nom, mesuree, tuple(deltas.round(10).items()))

# ---------------------------------------------------------------- Résultat
avant = retouche.apercu_srgb(mesuree.photo.rgb, mesuree.photo.profil)
colonne_avant, colonne_apres = st.columns(2)
colonne_avant.image(avant, caption="Avant", width="stretch")
colonne_apres.image(apres, caption=f"Après · {style}", width="stretch")

base_nom = Path(nom).stem
colonne_jpeg, colonne_tiff = st.columns(2)
colonne_jpeg.download_button(
    "⬇️ Télécharger la photo retouchée", jpeg, file_name=f"{base_nom}_retouche.jpg",
    mime="image/jpeg", type="primary", width="stretch", on_click="ignore",
)
colonne_tiff.download_button(
    "Télécharger en TIFF 16 bits", tiff,
    file_name=f"{base_nom}_retouche.tif", mime="image/tiff", width="stretch", on_click="ignore",
)

if mesuree.photo.origine != "raw":
    st.caption(
        "ℹ️ Le modèle a appris sur des RAW sans retouche. Une photo JPEG ou PNG a déjà été traitée par "
        "l’appareil, le résultat peut être moins juste."
    )

with st.expander("Détails de la retouche"):
    base = {m: mesuree.entrees[f"{m}_base"] for m in retouche.MESURES}
    bilan = pd.DataFrame({
        "Avant": base,
        "Δ prédit": {m: float(deltas[c]) for m, c in retouche.CIBLES_PAR_MESURE.items()},
        "Cible": resultat.cibles,
        "Obtenu": resultat.obtenu,
    })
    bilan.index = ["Luminosité", "Contraste", "Chroma"]
    st.dataframe(
        bilan.style.format("{:+.4f}", subset=["Δ prédit"]).format("{:.4f}", subset=["Avant", "Cible", "Obtenu"]),
        width="stretch",
    )
    st.caption(
        f"Modèle « {nom_modele} » entraîné sur {Path(chemin).name}. "
        f"Clarté × {resultat.gain:.3f} {resultat.decalage:+.3f} · chroma × {resultat.gain_chroma:.3f}."
    )
    st.markdown("**Écarts prédits pour chaque expert**")
    st.dataframe(par_expert.style.format("{:+.4f}"), width="stretch")
    if imputees:
        st.caption(f"{len(imputees)} entrée(s) remplacée(s) par la médiane du dataset : {', '.join(imputees)}")

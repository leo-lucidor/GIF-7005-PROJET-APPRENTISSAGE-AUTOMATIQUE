"""Interface de test du dataset final FiveK.

Lancer depuis le dossier du projet :

    streamlit run interface/app_test_dataset.py
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from fivek_evaluation import (
    DOSSIER_FINAL,
    charger_dataset,
    controles_dataset,
    evaluer,
    evaluer_validation_croisee,
    lister_datasets,
    metriques_par_expert,
    partition_par_photo,
)
from fivek_modeles import MODELES, creer_modele
import fivek_retouche as retouche


st.set_page_config(page_title="Test du dataset FiveK", layout="wide")

LIBELLES = {
    "delta_luminosite": "Δ luminosité",
    "delta_contraste": "Δ contraste",
    "delta_chroma": "Δ chroma",
}


def libelle(cible: str) -> str:
    return LIBELLES.get(cible, cible)


@st.cache_data(show_spinner="Chargement du dataset…")
def charger_depuis_chemin(chemin: str):
    return charger_dataset(chemin)


@st.cache_data(show_spinner="Chargement du dataset…")
def charger_depuis_upload(contenu_csv: bytes, nom: str, contenu_json: bytes | None):
    schema = json.loads(contenu_json.decode("utf-8")) if contenu_json else None
    return charger_dataset(io.BytesIO(contenu_csv), schema=schema, source=nom)


# ---------------------------------------------------------------- Source
st.sidebar.header("Dataset")
datasets_locaux = lister_datasets()
choix_source = st.sidebar.radio(
    "Source",
    ["Fichier local (DATASET/fivek_final)", "Téléverser un CSV"],
    index=0 if datasets_locaux else 1,
)

ds = None
try:
    if choix_source.startswith("Fichier local"):
        if datasets_locaux:
            chemin = st.sidebar.selectbox("CSV", datasets_locaux, format_func=lambda p: p.name)
            ds = charger_depuis_chemin(str(chemin))
        else:
            st.sidebar.info(f"Aucun CSV dans `{DOSSIER_FINAL.relative_to(DOSSIER_FINAL.parents[1])}`.")
    else:
        csv = st.sidebar.file_uploader("CSV final du notebook 04", type="csv")
        schema = st.sidebar.file_uploader("Schéma JSON associé (facultatif)", type="json")
        if csv is not None:
            ds = charger_depuis_upload(csv.getvalue(), csv.name, schema.getvalue() if schema else None)
except Exception as erreur:  # message lisible dans l’interface
    st.error(f"Impossible de charger le dataset : {erreur}")

st.title("Test du dataset FiveK")
if ds is None:
    st.info(
        "Placer le CSV final et son JSON dans `DATASET/fivek_final/` (téléchargés depuis le Drive), "
        "ou téléverser le CSV dans la barre latérale."
    )
    st.stop()

d = ds.donnees
st.caption(
    f"{Path(ds.source).name} · {len(d):,} lignes · {d['photo_id'].nunique():,} photos · "
    f"{len(ds.entrees)} entrées · {len(ds.cibles)} cibles"
    + ("" if ds.schema else " · schéma JSON absent, entrées déduites des colonnes numériques")
)

# ---------------------------------------------------------------- Réglages
st.sidebar.header("Évaluation")
modeles_choisis = st.sidebar.multiselect(
    "Modèles", list(MODELES), default=["Moyenne globale", "Moyenne par expert"]
)
mode = st.sidebar.radio("Protocole", ["Partition entraînement / test", "Validation croisée"])
graine = st.sidebar.number_input("Graine aléatoire", value=0, step=1)
if mode.startswith("Partition"):
    part_test = st.sidebar.slider("Part des photos en test", 0.05, 0.5, 0.2, 0.05)
else:
    n_plis = st.sidebar.slider("Nombre de plis", 2, 10, 5)
st.sidebar.caption("Les cinq retouches d’une photo restent toujours dans la même partition (groupement par `photo_id`).")

onglet_apercu, onglet_eval, onglet_photo, onglet_retouche = st.tabs(
    ["Aperçu du dataset", "Évaluation des modèles", "Prédiction par photo", "Retoucher une photo"]
)

# ---------------------------------------------------------------- Aperçu
with onglet_apercu:
    st.subheader("Contrôles de cohérence")
    controles = controles_dataset(ds)
    st.dataframe(
        controles.assign(OK=controles["OK"].map({True: "✅", False: "❌"})),
        hide_index=True, width="stretch",
    )

    st.subheader("Cibles")
    st.dataframe(d[ds.cibles].describe().T.rename(index=LIBELLES).round(4), width="stretch")
    colonnes = st.columns(len(ds.cibles))
    for colonne, cible in zip(colonnes, ds.cibles):
        fig = px.histogram(d, x=cible, color="expert", nbins=60, barmode="overlay", opacity=0.55,
                           category_orders={"expert": sorted(d["expert"].unique())})
        fig.update_layout(title=libelle(cible), height=320, margin=dict(l=10, r=10, t=40, b=10), legend_title=None)
        colonne.plotly_chart(fig, width="stretch")

    st.subheader("Moyenne des cibles par expert")
    st.dataframe(d.groupby("expert")[ds.cibles].agg(["mean", "std"]).round(4), width="stretch")

    st.subheader("Corrélation des entrées avec les cibles")
    correlations = d[ds.entrees + ds.cibles].corr()[ds.cibles].drop(index=ds.cibles).rename(columns=LIBELLES)
    tri = correlations.abs().max(axis=1).sort_values(ascending=False).index
    nb = st.slider("Nombre d’entrées affichées", 5, len(ds.entrees), min(20, len(ds.entrees)))
    fig = px.imshow(correlations.loc[tri[:nb]], color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    aspect="auto", text_auto=".2f")
    fig.update_layout(height=max(300, 22 * nb), margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

    with st.expander("Explorer une entrée"):
        entree = st.selectbox("Entrée", ds.entrees)
        cible = st.selectbox("Cible", ds.cibles, format_func=libelle)
        echantillon = d.sample(min(len(d), 5000), random_state=0)
        fig = px.scatter(echantillon, x=entree, y=cible, color="expert", opacity=0.4)
        st.plotly_chart(fig, width="stretch")

    with st.expander("Premières lignes"):
        st.dataframe(d.head(50), width="stretch")

# ---------------------------------------------------------------- Évaluation
with onglet_eval:
    if not modeles_choisis:
        st.info("Choisir au moins un modèle dans la barre latérale.")
    else:
        with st.expander("Description des modèles"):
            for nom in modeles_choisis:
                st.markdown(f"**{nom}** · {creer_modele(nom).description}")

        if mode.startswith("Partition"):
            entrainement, test = partition_par_photo(d, part_test, int(graine))
            st.caption(f"Entraînement {entrainement.sum():,} lignes · test {test.sum():,} lignes")
            resultats = {}
            for nom in modeles_choisis:
                with st.spinner(f"Entraînement · {nom}"):
                    resultats[nom] = evaluer(ds, nom, entrainement, test)
            st.session_state["resultats"] = resultats

            tableau = pd.concat({nom: r.metriques for nom, r in resultats.items()}, names=["modèle"])
            st.subheader("Métriques sur le test")
            for cible in ds.cibles:
                st.markdown(f"**{libelle(cible)}**")
                st.dataframe(tableau.xs(cible, level="cible").style.format("{:.4f}"), width="stretch")

            st.subheader("Prédictions et valeurs réelles")
            modele_vu = st.selectbox("Modèle", modeles_choisis, key="modele_dispersion")
            p = resultats[modele_vu].predictions
            colonnes = st.columns(len(ds.cibles))
            for colonne, cible in zip(colonnes, ds.cibles):
                echantillon = p.sample(min(len(p), 4000), random_state=0)
                fig = px.scatter(echantillon, x=cible, y=f"pred_{cible}", color="expert", opacity=0.4,
                                 labels={cible: "réel", f"pred_{cible}": "prédit"})
                bornes = [p[cible].min(), p[cible].max()]
                fig.add_trace(go.Scatter(x=bornes, y=bornes, mode="lines", line=dict(dash="dash", color="grey"),
                                         showlegend=False))
                fig.update_layout(title=libelle(cible), height=340, margin=dict(l=10, r=10, t=40, b=10),
                                  legend_title=None)
                colonne.plotly_chart(fig, width="stretch")

            st.subheader("Erreur par expert")
            par_expert = metriques_par_expert(resultats[modele_vu], ds.cibles)
            metrique = st.radio("Métrique", ["MAE", "RMSE", "R²", "Biais"], horizontal=True)
            st.dataframe(par_expert[metrique].unstack("cible").rename(columns=LIBELLES).style.format("{:.4f}"),
                         width="stretch")

            st.download_button(
                "Télécharger les prédictions (CSV)",
                p.to_csv(index=False).encode("utf-8"),
                file_name=f"predictions_{modele_vu.replace(' ', '_')}.csv",
            )
        else:
            lignes = []
            for nom in modeles_choisis:
                with st.spinner(f"Validation croisée · {nom}"):
                    moyenne, ecart = evaluer_validation_croisee(ds, nom, n_plis, int(graine))
                for cible in ds.cibles:
                    ligne = {"modèle": nom, "cible": libelle(cible)}
                    for m in moyenne.columns:
                        ligne[m] = f"{moyenne.loc[cible, m]:.4f} ± {ecart.loc[cible, m]:.4f}"
                    lignes.append(ligne)
            st.subheader(f"Métriques moyennes sur {n_plis} plis (± écart-type)")
            st.dataframe(pd.DataFrame(lignes).set_index(["cible", "modèle"]).sort_index(),
                         width="stretch")

# ---------------------------------------------------------------- Par photo
with onglet_photo:
    resultats = st.session_state.get("resultats")
    if not resultats or not mode.startswith("Partition"):
        st.info("Lancer une évaluation en mode « Partition entraînement / test » pour inspecter les photos du test.")
    else:
        premier = next(iter(resultats.values())).predictions
        photos = np.sort(premier["photo_id"].unique())
        photo = st.selectbox("Photo du test (photo_id)", photos)
        lignes = d.loc[d["photo_id"] == photo]
        infos = [c for c in ["luminosite_base", "contraste_base", "chroma_base"] if c in d.columns]
        if infos:
            st.dataframe(lignes[infos].head(1).round(4), hide_index=True)
        for cible in ds.cibles:
            table = premier.loc[premier["photo_id"] == photo, ["expert", cible]].set_index("expert")
            table.columns = ["réel"]
            for nom, r in resultats.items():
                pr = r.predictions
                table[nom] = pr.loc[pr["photo_id"] == photo].set_index("expert")[f"pred_{cible}"]
            st.markdown(f"**{libelle(cible)}**")
            fig = px.bar(table.reset_index().melt(id_vars="expert", var_name="série", value_name="valeur"),
                         x="expert", y="valeur", color="série", barmode="group")
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), legend_title=None)
            st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- Retouche d’une nouvelle photo
@st.cache_resource(show_spinner="Entraînement du modèle sur tout le dataset…")
def modele_entraine(source: str, nb_lignes: int, nom_modele: str, _ds):
    X = _ds.donnees[["expert", *_ds.entrees]]
    return creer_modele(nom_modele).fit(X, _ds.donnees[_ds.cibles])


@st.cache_resource(show_spinner="Lecture et mesure de la photo…", max_entries=3)
def photo_mesuree(contenu: bytes, nom: str):
    return retouche.mesurer_photo(retouche.lire_photo(contenu, nom))


@st.cache_data(show_spinner="Analyse de la scène avec OneFormer…", max_entries=3)
def mesures_oneformer(contenu: bytes, nom: str, _photo, categories_json: str, seuil: float):
    return retouche.mesurer_oneformer(_photo, json.loads(categories_json), seuil)


with onglet_retouche:
    st.markdown(
        "Dépose une photo non retouchée. L’application mesure ses entrées, prédit les écarts de "
        "luminosité, de contraste et de chroma d’un expert, puis applique la correction."
    )
    if list(ds.cibles) != list(retouche.CIBLES_PAR_MESURE.values()):
        st.warning(f"La retouche attend les cibles {list(retouche.CIBLES_PAR_MESURE.values())}.")
        st.stop()

    colonne_gauche, colonne_droite = st.columns([2, 1])
    with colonne_droite:
        defaut = "Ridge · toutes les entrées + expert"
        nom_modele = st.selectbox(
            "Modèle", list(MODELES), index=list(MODELES).index(defaut) if defaut in MODELES else 0,
            key="modele_retouche",
        )
        styles = ["Moyenne des 5 experts", *[f"Expert {e}" for e in sorted(d["expert"].unique())]]
        style = st.radio("Style de retouche", styles, index=min(3, len(styles) - 1), key="style_retouche")
        categories = ds.schema.get("categories") or []
        utiliser_oneformer = False
        if categories:
            if retouche.oneformer_installe():
                utiliser_oneformer = st.checkbox(
                    "Analyser la scène avec OneFormer", value=True,
                    help="Télécharge le checkpoint au premier usage. Sinon, les entrées OneFormer "
                         "prennent la médiane du dataset.",
                )
            else:
                st.caption("PyTorch et Transformers absents : les entrées OneFormer prennent la médiane du dataset.")
    with colonne_gauche:
        fichier = st.file_uploader(
            "Photo à retoucher",
            type=[*retouche.EXTENSIONS_RAW, *retouche.EXTENSIONS_IMAGE],
            help="RAW (DNG, CR2, NEF, ARW…) de préférence, ou JPEG, PNG, TIFF.",
        )

    if fichier is None:
        st.info("Glisser-déposer une photo ci-dessus pour lancer la retouche.")
        st.stop()

    contenu, nom = fichier.getvalue(), fichier.name
    try:
        mesuree = photo_mesuree(contenu, nom)
    except Exception as erreur:
        st.error(f"Impossible de lire la photo : {erreur}")
        st.stop()
    if mesuree.photo.origine != "raw":
        st.warning(
            "Le modèle a appris sur des RAW développés sans retouche par LibRaw. Un JPEG ou un PNG a déjà "
            "été traité par l’appareil, donc la correction prédite est moins fiable."
        )

    mesures = dict(mesuree.entrees)
    if utiliser_oneformer:
        try:
            mesures.update(mesures_oneformer(
                contenu, nom, mesuree.photo, json.dumps(categories),
                float(ds.schema.get("seuil_score_max_strict", 0.5)),
            ))
        except Exception as erreur:
            st.warning(f"OneFormer indisponible ({erreur}). Médiane du dataset utilisée.")
    entrees_photo, imputees = retouche.completer_entrees(mesures, ds.entrees, d)

    modele = modele_entraine(ds.source, len(d), nom_modele, ds)
    experts = sorted(d["expert"].unique())
    par_expert = retouche.predire_deltas(modele, entrees_photo, experts, ds.cibles)
    deltas = par_expert.mean() if style.startswith("Moyenne") else par_expert.loc[style.split()[-1]]

    with st.spinner("Application de la retouche…"):
        resultat = retouche.appliquer_retouche(mesuree, deltas.to_dict())

    avant = retouche.apercu_srgb(mesuree.photo.rgb, mesuree.photo.profil)
    apres = retouche.apercu_srgb(resultat.rgb, retouche.images.srgb_profile)
    colonne_avant, colonne_apres = st.columns(2)
    colonne_avant.image(avant, caption="Avant · photo d’origine", width="stretch")
    colonne_apres.image(apres, caption=f"Après · {style} · {nom_modele}", width="stretch")

    base = {m: mesuree.entrees[f"{m}_base"] for m in retouche.MESURES}
    bilan = pd.DataFrame({
        "Avant": base,
        "Δ prédit": {m: float(deltas[c]) for m, c in retouche.CIBLES_PAR_MESURE.items()},
        "Cible": resultat.cibles,
        "Obtenu": resultat.obtenu,
    })
    bilan.index = ["Luminosité", "Contraste", "Chroma"]
    st.dataframe(bilan.style.format("{:+.4f}", subset=["Δ prédit"]).format("{:.4f}", subset=["Avant", "Cible", "Obtenu"]),
                 width="stretch")
    st.caption(
        f"Clarté × {resultat.gain:.3f} {resultat.decalage:+.3f} · chroma × {resultat.gain_chroma:.3f}. "
        "L’écart entre cible et obtenu vient des tons écrêtés et des couleurs hors gamut sRGB."
    )

    base_nom = Path(nom).stem
    colonne_jpeg, colonne_tiff = st.columns(2)
    colonne_jpeg.download_button("Télécharger la photo retouchée (JPEG)", retouche.encoder_jpeg(resultat.rgb),
                                 file_name=f"{base_nom}_retouche.jpg", mime="image/jpeg", width="stretch")
    colonne_tiff.download_button("Télécharger en TIFF 16 bits", retouche.encoder_tiff16(resultat.rgb),
                                 file_name=f"{base_nom}_retouche.tif", mime="image/tiff", width="stretch")

    with st.expander("Écarts prédits pour chaque expert"):
        st.dataframe(par_expert.rename(columns=LIBELLES).style.format("{:+.4f}"), width="stretch")
    with st.expander("Entrées mesurées sur la photo"):
        if imputees:
            st.caption(f"{len(imputees)} entrée(s) remplacée(s) par la médiane du dataset : {', '.join(imputees)}")
        st.dataframe(entrees_photo.rename("valeur").to_frame(), width="stretch")

"""Point d’entrée de l’interface FiveK.

Lancer depuis le dossier du projet :

    streamlit run interface/app.py

La page d’accueil retouche une photo déposée par glisser-déposer. La page
« Test du dataset » regroupe l’aperçu du dataset et l’évaluation des modèles.
"""

import streamlit as st

st.set_page_config(page_title="Retouche automatique FiveK", page_icon="📷", layout="wide")

navigation = st.navigation(
    [
        st.Page("page_retouche.py", title="Retoucher une photo", icon="📷", default=True),
        st.Page("app_test_dataset.py", title="Test du dataset", icon="📊", url_path="test-dataset"),
    ],
    position="top",
)
navigation.run()

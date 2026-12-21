"""Tableau de bord TransMobil SA (EF4.3, tâche T25).

Pages : chat avec l'agent (partie B) et couverture glissante (partie A).
L'API doit tourner (make serve) ; son adresse vient de API_URL (défaut http://localhost:8000).

Lancement :
    streamlit run dashboard/streamlit_app.py
"""

import streamlit as st

page = st.navigation(
    [
        st.Page(
            "app_pages/chat.py",
            title="Assistant trajets",
            icon=":material/chat:",
            help="Posez une question en français sur un trajet : durée, ligne la plus sûre, "
            "heure de départ au plus tard. L'agent répond avec des intervalles conformes.",
        ),
        st.Page(
            "app_pages/couverture.py",
            title="Couverture",
            icon=":material/monitoring:",
            help="Couverture glissante des intervalles par mode, avec alerte sous 85 %.",
        ),
    ],
    position="top",
)
st.title(page.title, anchor=False)
page.run()

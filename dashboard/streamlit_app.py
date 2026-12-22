"""Tableau de bord TransMobil SA (EF4.3, tâche T25).

Trois onglets :
- Trajet             (partie A — Noumbé) : app_pages/trajet.py ;
- Assistant trajets  (partie B — Alizée) : app_pages/chat.py, dialogue avec l'agent via POST /chat ;
- Couverture         (partie A — Noumbé) : app_pages/couverture.py.
Chaque onglet exécute sa page telle quelle. Style commun : ui.py et .streamlit/config.toml.
L'API doit tourner (make serve) ; son adresse vient de API_URL (défaut http://localhost:8000).

Lancement :
    streamlit run dashboard/streamlit_app.py
"""

import runpy
from pathlib import Path

import streamlit as st
import ui

PAGES = Path(__file__).parent / "app_pages"

st.set_page_config(page_title="TransMobil SA", page_icon="🚌", layout="wide")
ui.setup()

for tab, page in zip(
    st.tabs(["Trajet", "Assistant trajets", "Couverture"]),
    ["trajet.py", "chat.py", "couverture.py"],
    strict=True,
):
    with tab:
        runpy.run_path(str(PAGES / page))

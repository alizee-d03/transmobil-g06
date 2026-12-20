"""Onglet couverture (T25, partie A — Noumbé) : à compléter avec les graphiques.

Version minimale pour que le tableau de bord démarre : couverture glissante de GET /coverage
et alerte sous 85 %.
"""

import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

window = st.segmented_control("Fenêtre", [7, 30, 92], default=7, format_func=lambda d: f"{d} jours")
try:
    cov = httpx.get(f"{API_URL}/coverage", params={"window_days": window or 7}, timeout=10).json()
except httpx.HTTPError:
    st.error(f"API injoignable à {API_URL}. Lancez make serve.", icon=":material/error:")
    st.stop()

if cov["coverage"] is None:
    st.info("Aucun retour de durée réelle sur cette fenêtre.", icon=":material/info:")
else:
    st.metric("Couverture glissante", f"{cov['coverage']:.1%}", help=f"{cov['n_feedbacks']} retours")
    if cov["alert"]:
        st.error("Couverture sous 85 % : recalibrer.", title="Alerte", icon=":material/warning:")
    st.table(
        {"mode": list(cov["by_segment"]), "couverture": [f"{v:.1%}" for v in cov["by_segment"].values()]},
        alt="Couverture glissante par mode de transport",
    )

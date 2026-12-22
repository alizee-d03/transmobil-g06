"""Onglet Couverture (T25, partie A — Noumbé) : supervision de la promesse de 90 %.

Pour l'équipe TransMobil : couverture glissante sur 7 jours (dates de la semaine), par mode
ou par météo, alerte sous 85 % en phrase simple, et historique du rejeu jour par jour (T24).
"""

from __future__ import annotations

from html import escape

import altair as alt
import pandas as pd
import streamlit as st
from ui import BADGES, EMERALD, LONGER, SHORTER, html

from transmobil.api import client

head, pick = st.columns([3, 1])
head.subheader("Couverture glissante sur 7 jours")
history = client.replay_history()
week = client.week_label(history)
if week:  # « aujourd'hui » = le dernier jour rejoué
    head.markdown(f"**{week}**")
head.caption(
    "Cet onglet sert à l'équipe TransMobil à vérifier que la promesse de 90 % est tenue : "
    "part des trajets réels arrivés dans l'intervalle annoncé, alerte sous 85 %."
)
segment = pick.selectbox("Segment", list(client.SEGMENT_NAMES), format_func=client.SEGMENT_NAMES.get)
code, cov = client.coverage(7, None if segment == "tous" else segment)
if code != 200:
    st.warning(
        client.MSG_DOWN if code == 0 or code >= 500 else f"Couverture indisponible ({cov.get('detail')})"
    )
elif cov["coverage"] is None and segment != "tous":  # ex. aucune forte pluie cette semaine
    st.info(
        f"Aucun trajet « {client.SEGMENT_NAMES[segment]} » sur les 7 derniers jours : "
        "pas de couverture à afficher pour ce segment cette semaine."
    )
elif cov["coverage"] is None:
    st.info("Pas encore de retour réel. Lancez le script de rejeu : python -m transmobil.api.replay")
else:
    tiles = {"Global": cov["coverage"]} | {
        client.SEGMENT_NAMES.get(k, k): v for k, v in cov["by_segment"].items()
    }
    if cov["alert"]:
        worst = client.worst_segment(tiles)
        if worst:
            html(f'<div class="tm-alert">⚠️ <b>{escape(client.alert_message(*worst))}</b></div>')
    for col, (name, value) in zip(st.columns(len(tiles)), tiles.items(), strict=True):
        level = client.coverage_level(value)
        bg, fg = BADGES[level]
        col.markdown(
            f"""<div class="tm-card"><div style="color:#4B5A54;font-size:14px">{escape(name)}</div>
<div style="font-size:38px;font-weight:700;margin:4px 0 8px">{client.fr_percent(value)}</div>
<span class="tm-badge" style="background:{bg};color:{fg}">{client.LEVELS[level]}</span></div>""",
            unsafe_allow_html=True,
        )
    st.caption(
        f"{cov['n_feedbacks']} retours réels sur la fenêtre · ≥ 90 % : conforme · "
        "85-90 % : à surveiller · < 85 % : alerte"
    )

st.subheader("Historique du rejeu, jour par jour")
if history is None:
    st.info("Aucun rejeu enregistré pour l'instant (data/replay/replay.csv).")
else:
    zones = pd.DataFrame({"bas": [client.TARGET, 0.6], "haut": [1.0, client.ALERT], "zone": ["ok", "alerte"]})
    bands = (
        alt.Chart(zones)
        .mark_rect(opacity=0.5)
        .encode(
            y="bas:Q",
            y2="haut:Q",
            color=alt.Color(
                "zone:N",
                scale=alt.Scale(domain=["ok", "alerte"], range=["#D1FAE5", "#FEE2E2"]),
                legend=None,
            ),
        )
    )
    curves = (
        alt.Chart(history)
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y(
                "couverture:Q",
                title="Couverture",
                scale=alt.Scale(domain=[0.6, 1.0]),
                axis=alt.Axis(format="%"),
            ),
            color=alt.Color(
                "serie:N",
                title=None,
                scale=alt.Scale(range=[EMERALD, SHORTER, LONGER, "#7C3AED", "#4B5A54"]),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=["date:T", "serie:N", alt.Tooltip("couverture:Q", format=".1%")],
        )
    )
    rules = pd.DataFrame({"y": [client.TARGET, client.ALERT], "c": [EMERALD, "#B91C1C"]})
    rule = (
        alt.Chart(rules)
        .mark_rule(strokeDash=[6, 4], strokeWidth=2)
        .encode(y="y:Q", color=alt.Color("c:N", scale=None))
    )
    st.altair_chart(
        alt.layer(bands, curves, rule).resolve_scale(color="independent").properties(height=360),
        use_container_width=True,
    )

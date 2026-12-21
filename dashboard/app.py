"""Tableau de bord TransMobil SA (EF4.3, tâche T25).

Trois onglets :
- Trajet      (partie A) : prédiction, intervalle visualisé, explication des 5 facteurs ;
- Couverture  (partie A) : couverture glissante 7 jours par segment, alerte sous 85 %,
                           historique du rejeu (T24) ;
- Assistant   (partie B) : dialogue avec l'agent via POST /chat.

Lancement (API démarrée) :  streamlit run dashboard/app.py
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, time

import altair as alt
import pandas as pd
import streamlit as st

from transmobil.api import client

st.set_page_config(page_title="TransMobil SA", page_icon="🚌", layout="wide")
st.title("🚌 TransMobil SA — durées de trajet fiables")

status, info = client.health()
if status == 200:
    st.caption(
        f"API : {info['status']} · modèle {info['model_version']} · {info['n_predictions']} prédictions"
    )
else:
    st.error(f"API indisponible : {info.get('detail')}")

tab_trip, tab_cov, tab_chat = st.tabs(["🧭 Trajet", "📈 Couverture", "💬 Assistant"])

# --------------------------------------------------------------------------- Trajet
with tab_trip:
    stops = client.stop_options()
    labels = list(stops)
    c1, c2 = st.columns(2)
    origin = c1.selectbox(
        "Arrêt de départ", labels, index=next(i for i, s in enumerate(labels) if "S032" in s)
    )
    dest = c2.selectbox("Arrêt d'arrivée", labels, index=next(i for i, s in enumerate(labels) if "S001" in s))
    c3, c4, c5 = st.columns(3)
    day = c3.date_input("Jour", date(2025, 10, 6))
    hour = c4.time_input("Heure de départ", time(7, 30), step=300)
    confidence = c5.slider("Niveau de confiance", 0.50, 0.99, 0.90, 0.01)

    if st.button("Prédire", type="primary"):
        departure = datetime.combine(day, hour).isoformat()
        code, pred = client.predict(stops[origin], stops[dest], departure, confidence)
        if code == 200:
            st.session_state["pred"] = pred
        else:
            st.session_state.pop("pred", None)
            st.warning(f"Erreur {code} : {pred.get('detail')}")

    pred = st.session_state.get("pred")
    if pred:
        st.success(client.interval_sentence(pred))
        m1, m2, m3 = st.columns(3)
        m1.metric("Au plus tôt", f"{pred['lower']:.1f} min")
        m2.metric("Durée typique (médiane)", f"{pred['q50']:.1f} min")
        m3.metric("Au plus tard", f"{pred['upper']:.1f} min")

        # Intervalle visualisé : une barre de lower à upper, un trait sur la médiane.
        band = pd.DataFrame(
            [{"lower": pred["lower"], "upper": pred["upper"], "q50": pred["q50"], "y": "trajet"}]
        )
        bar = (
            alt.Chart(band)
            .mark_bar(height=26, cornerRadius=4, color="#84b9f3")
            .encode(
                x=alt.X("lower:Q", title="Durée (min)", scale=alt.Scale(zero=True)),
                x2="upper:Q",
                y=alt.Y("y:N", axis=None),
            )
        )
        tick = alt.Chart(band).mark_tick(thickness=3, size=34, color="#0f4a96").encode(x="q50:Q", y="y:N")
        st.altair_chart((bar + tick).properties(height=90), use_container_width=True)

        with st.expander("Pourquoi cette durée ? (5 facteurs principaux, SHAP)"):
            code, expl = client.explain(pred["trip_id"])
            if code == 200:
                factors = pd.DataFrame(expl["factors"])
                factors["libellé"] = factors["feature"] + " = " + factors["value"].astype(str)
                factors["effet"] = factors["contribution_min"].map(
                    lambda v: "allonge" if v > 0 else "raccourcit"
                )
                chart = (
                    alt.Chart(factors)
                    .mark_bar(cornerRadius=3)
                    .encode(
                        x=alt.X("contribution_min:Q", title="Effet sur la durée médiane (min)"),
                        y=alt.Y("libellé:N", sort=None, title=None),
                        color=alt.Color(
                            "effet:N",
                            scale=alt.Scale(domain=["allonge", "raccourcit"], range=["#f47230", "#257de0"]),
                            legend=alt.Legend(title=None, orient="top"),
                        ),
                        tooltip=["feature", "value", "contribution_min"],
                    )
                )
                st.altair_chart(chart, use_container_width=True)
            else:
                st.info(f"Explication indisponible ({code}) : {expl.get('detail')}")

# ----------------------------------------------------------------------- Couverture
with tab_cov:
    st.subheader("Couverture glissante sur 7 jours")
    segment = st.selectbox("Segment", ["tous", "bus", "brt", "minibus", "sec", "pluie_legere", "forte_pluie"])
    code, cov = client.coverage(7, None if segment == "tous" else segment)
    if code != 200:
        st.warning(f"Erreur {code} : {cov.get('detail')}")
    elif cov["coverage"] is None:
        st.info("Pas encore de retour réel. Lancez le script de rejeu : python -m transmobil.api.replay")
    else:
        if cov["alert"]:
            st.error(f"⚠️ ALERTE : couverture sous {client.ALERT:.0%} sur au moins un segment")
        else:
            st.success(f"Couverture tenue (au-dessus de {client.ALERT:.0%})")
        cols = st.columns(len(cov["by_segment"]) + 1)
        cols[0].metric("Global", f"{cov['coverage']:.1%}", f"{cov['coverage'] - client.TARGET:+.1%} vs 90 %")
        for col, (name, value) in zip(cols[1:], cov["by_segment"].items(), strict=True):
            col.metric(name, f"{value:.1%}", f"{value - client.TARGET:+.1%}")
        st.caption(f"{cov['n_feedbacks']} retours réels sur la fenêtre.")

    st.subheader("Historique du rejeu jour par jour")
    history = client.replay_history()
    if history is None:
        st.info("Aucun rejeu enregistré (data/replay/replay.csv).")
    else:
        lines = (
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
                color=alt.Color("serie:N", title=None),
                tooltip=["date:T", "serie:N", alt.Tooltip("couverture:Q", format=".1%")],
            )
        )
        rules = pd.DataFrame({"y": [client.TARGET, client.ALERT], "seuil": ["objectif 90 %", "alerte 85 %"]})
        rule = (
            alt.Chart(rules)
            .mark_rule(strokeDash=[6, 4])
            .encode(
                y="y:Q", color=alt.Color("seuil:N", scale=alt.Scale(range=["#0b0b0b", "#d6312b"]), title=None)
            )
        )
        st.altair_chart(
            alt.layer(lines, rule).resolve_scale(color="independent").properties(height=380),
            use_container_width=True,
        )

# ------------------------------------------------------------------------ Assistant
with tab_chat:
    st.subheader("Assistant TransMobil")
    st.session_state.setdefault("session_id", str(uuid.uuid4()))
    st.session_state.setdefault("messages", [])
    for msg in st.session_state["messages"]:
        st.chat_message(msg["role"]).write(msg["content"])
    if prompt := st.chat_input("Ex. : je pars de Parcelles à 7h30, j'arrive à Plateau quand ?"):
        st.session_state["messages"].append({"role": "user", "content": prompt})
        st.chat_message("user").write(prompt)
        code, answer = client.chat(prompt, st.session_state["session_id"])
        text = answer.get("answer") if code == 200 else f"(Assistant indisponible : {answer.get('detail')})"
        st.session_state["messages"].append({"role": "assistant", "content": text})
        st.chat_message("assistant").write(text)

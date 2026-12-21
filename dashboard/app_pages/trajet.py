"""Onglet Trajet (T25, partie A — Noumbé) : prédiction d'un trajet pour l'usager.

Formulaire (arrêts reliés directement, jour 2025, heure de service), durée et intervalle
garanti à 90 %, avertissement si le mode tient mal sa promesse, plan de la ligne arrêt
par arrêt, et « Pourquoi cette durée ? » (SHAP en mots simples, avec un résumé).
"""

from __future__ import annotations

import math
from datetime import date, datetime, time
from html import escape
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from ui import EMERALD, EMERALD_DARK, LONGER, SHORTER, html

from transmobil.api import client


def interval_bar(pred: dict[str, Any]) -> str:
    """Barre de l'intervalle : au plus tôt, médiane, au plus tard, écrits sur la barre."""
    lo, q50, hi = pred["lower"], pred["q50"], pred["upper"]
    span = max(hi - lo, 1e-6)
    start, end = max(0.0, lo - 0.2 * span), hi + 0.15 * span

    def pos(v: float) -> float:
        return 100 * (v - start) / (end - start)

    marks = [("au plus tôt", lo, "#3D4B45"), ("médiane", q50, EMERALD_DARK), ("au plus tard", hi, "#3D4B45")]
    labels = "".join(
        f'<span style="position:absolute;left:{pos(v):.1f}%;top:0;transform:translateX(-50%);'
        f'font-size:12px;color:{c};white-space:nowrap">{name}</span>'
        f'<span style="position:absolute;left:{pos(v):.1f}%;top:52px;transform:translateX(-50%);'
        f'font-size:14px;font-weight:600;white-space:nowrap">{client.fr_number(v)} min</span>'
        for name, v, c in marks
    )
    return (
        '<div style="position:relative;height:76px;margin:14px 0 4px">'
        '<div style="position:absolute;left:0;right:0;top:28px;height:4px;'
        'background:#E5ECE8;border-radius:2px"></div>'
        f'<div style="position:absolute;left:{pos(lo):.1f}%;width:{pos(hi) - pos(lo):.1f}%;'
        "top:20px;height:20px;"
        'background:#A7F3D0;border-radius:10px"></div>'
        f'<div style="position:absolute;left:{pos(q50):.1f}%;top:14px;width:4px;height:32px;margin-left:-2px;'
        f'background:{EMERALD_DARK};border-radius:2px"></div>{labels}</div>'
    )


def line_strip(stops: list[tuple[str, str]]) -> str:
    """Plan « comme dans le bus » : la ligne en vert, un peu courbée, les arrêts dans l'ordre."""
    pts = [(46 + 16 * math.sin(i * 0.55), 22 + i * 31) for i in range(len(stops))]
    height = pts[-1][1] + 22
    path = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    parts = [
        f'<svg width="100%" viewBox="0 0 460 {height:.0f}" role="img" style="font-family:inherit" '
        'aria-label="Arrêts de la ligne, dans l&#39;ordre">',
        f'<path d="{path}" fill="none" stroke="{EMERALD}" stroke-width="5" stroke-linejoin="round"/>',
    ]
    last = len(stops) - 1
    for i, ((name, commune), (x, y)) in enumerate(zip(stops, pts, strict=True)):
        name, commune = escape(name), escape(commune)
        if i in (0, last):
            tag = "Départ" if i == 0 else "Arrivée"
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="{EMERALD_DARK}" '
                'stroke="#fff" stroke-width="3"/>'
                f'<text x="{x + 22:.1f}" y="{y + 5:.1f}" font-size="15" font-weight="700" '
                f'fill="{EMERALD_DARK}">'
                f'{tag} : {name} <tspan font-weight="400" fill="#5B6B64">({commune})</tspan></text>'
            )
        else:
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#fff" stroke="{EMERALD}" stroke-width="2.5"/>'
                f'<text x="{x + 22:.1f}" y="{y + 4.5:.1f}" font-size="13" fill="#14201B">'
                f'{name} <tspan fill="#7A8A83">({commune})</tspan></text>'
            )
    return f'<div style="max-width:560px">{"".join(parts)}</svg></div>'


def factors_chart(factors: list[dict[str, Any]]) -> alt.LayerChart:
    """Les 5 facteurs SHAP, noms en entier, minutes écrites au bout de chaque barre."""
    df = pd.DataFrame(factors)
    df["facteur"] = [client.plain_label(f) for f in factors]  # mêmes mots que le résumé
    df["effet"] = ["rallonge" if v > 0 else "raccourcit" for v in df["contribution_min"]]
    df["texte"] = [client.minutes_text(v) for v in df["contribution_min"]]
    low, high = min(0.0, df["contribution_min"].min()), max(0.0, df["contribution_min"].max())
    pad = 0.2 * (high - low or 1.0)  # place pour écrire les minutes au bout des barres
    domain = [low - pad, high + pad]
    y = alt.Y("facteur:N", sort=None, title=None, axis=alt.Axis(labelLimit=0, labelFontSize=14, ticks=False))
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadius=4, height=18)
        .encode(
            x=alt.X(
                "contribution_min:Q", title="Minutes en plus ou en moins", scale=alt.Scale(domain=domain)
            ),
            y=y,
            color=alt.Color(
                "effet:N",
                scale=alt.Scale(domain=["rallonge", "raccourcit"], range=[LONGER, SHORTER]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=["facteur", "texte"],
        )
    )

    def values(sign: str) -> alt.Chart:
        part = df[df["contribution_min"] > 0] if sign == "+" else df[df["contribution_min"] <= 0]
        align, dx = ("left", 6) if sign == "+" else ("right", -6)
        return (
            alt.Chart(part)
            .mark_text(fontWeight="bold", fontSize=13, dx=dx, align=align, color="#14201B")
            .encode(x="contribution_min:Q", y=y, text="texte:N")
        )

    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#9AA8A2").encode(x="x:Q")
    return alt.layer(bars, zero, values("+"), values("-")).properties(height=230)


stops = client.stop_options()
labels = list(stops)
lines = client.load_lines()
names = client.stop_names()
left, right = st.columns([1, 2], gap="large")

with left, st.container(border=True):
    st.markdown("**Votre trajet**")
    origin = st.selectbox(
        "Arrêt de départ", labels, index=next(i for i, s in enumerate(labels) if "S032" in s)
    )
    # Filtre : seuls les arrêts reliés directement au départ (sans changer de bus).
    reachable = client.reachable_stops(stops[origin], lines)
    dest_labels = [s for s in labels if stops[s] in reachable]
    dest = st.selectbox(
        "Arrêt d'arrivée",
        dest_labels,
        index=next((i for i, s in enumerate(dest_labels) if "S001" in s), 0),
    )
    st.caption(f"{len(dest_labels)} arrêts reliés directement à {client.stop_name(origin)}")
    # Le modèle ne connaît que 2025 ; le service roule de 5h à 23h.
    day = st.date_input(
        "Jour",
        date(2025, 10, 6),
        min_value=date(2025, 1, 1),
        max_value=date(2025, 12, 31),
        format="DD/MM/YYYY",
    )
    # Deux listes : heures de service seulement (5h-22h), minutes de 5 en 5.
    c1, c2 = st.columns(2)
    hh = c1.selectbox(
        "Heure de départ",
        client.SERVICE_HOURS,
        index=client.SERVICE_HOURS.index(7),
        format_func="{:02d} h".format,
    )
    mm = c2.selectbox(
        "Minute de départ", client.MINUTES, index=client.MINUTES.index(30), format_func="{:02d}".format
    )
    hour = time(hh, mm)
    if st.button("Prédire la durée", type="primary", use_container_width=True):
        st.session_state.pop("pred", None)
        problem = client.check_trip(stops[origin], stops[dest], hour)
        if problem:
            st.warning(problem)
        else:
            departure = datetime.combine(day, hour).isoformat()
            code, pred = client.predict(stops[origin], stops[dest], departure, client.CONFIDENCE)
            if code == 200:
                pred["trip"] = (stops[origin], stops[dest])  # pour tracer la ligne ensuite
                st.session_state["pred"] = pred
            else:
                st.warning(client.error_message(code, pred.get("detail"), origin, dest))

with right:
    pred = st.session_state.get("pred")
    if not pred:
        html(
            '<div class="tm-card" style="color:#5B6B64">Choisissez un trajet puis cliquez sur '
            "<b>Prédire la durée</b>.</div>"
        )
    else:
        html(
            f"""<div class="tm-card">
<span class="tm-tag">Ligne {escape(str(pred["line_id"]))} · {escape(str(pred["mode"]))}</span>
<div style="display:flex;align-items:baseline;gap:18px;margin-top:12px;flex-wrap:wrap">
<span class="tm-big">{client.fr_number(pred["q50"])} min</span>
<span style="font-size:17px;color:#3D4B45">entre <b>{client.fr_number(pred["lower"])}</b> et
<b>{client.fr_number(pred["upper"])} min</b></span></div>
{interval_bar(pred)}
<div style="color:#065F46;font-weight:600;font-size:14px">✓ Intervalle garanti à 90 %</div></div>"""
        )
        # Prévient l'usager si son mode de transport tient mal la promesse ces derniers jours.
        cov_code, cov = client.coverage(7)
        if cov_code == 200 and cov.get("by_segment"):
            warning = client.mode_warning(str(pred["mode"]), cov["by_segment"])
            if warning:
                st.warning(warning, icon="⚠️")
        # Plan de la ligne, arrêt par arrêt, dans le sens du trajet.
        line_id = str(pred["line_id"])
        path = client.trip_stops(lines[line_id], *pred["trip"])
        with st.container(border=True):
            st.markdown(
                f"**Votre ligne : {escape(line_id)}, arrêt par arrêt** · {client.stops_between_text(path)}"
            )
            html(line_strip([names[s] for s in path]))
        with st.container(border=True):
            st.markdown("**Pourquoi cette durée ?**")
            code, expl = client.explain(pred["trip_id"])
            if code == 200:
                st.altair_chart(factors_chart(expl["factors"]), use_container_width=True)
                # Le résumé sous le graphique, pour vérifier sa lecture des barres.
                longer, shorter = client.factor_summary(expl["factors"])
                summary = [
                    f'<div style="margin:4px 0"><span style="color:{c}">■</span> {escape(t)}</div>'
                    for c, t in ((LONGER, longer), (SHORTER, shorter))
                    if t
                ]
                html(f"<div style='font-size:15px'><b>En résumé</b>{''.join(summary)}</div>")
            else:
                st.info(f"Explication indisponible ({code}) : {expl.get('detail')}")

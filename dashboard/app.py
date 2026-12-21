"""Tableau de bord TransMobil SA (EF4.3, tâche T25).

Trois onglets :
- Trajet      (partie A) : prédiction, intervalle visualisé, explication des 5 facteurs ;
- Couverture  (partie A) : couverture glissante 7 jours par segment, alerte sous 85 %,
                           historique du rejeu (T24) ;
- Assistant   (partie B) : dialogue avec l'agent via POST /chat.

Style : vert émeraude sur fond clair (thème dans .streamlit/config.toml). Le vert sert
à la marque ; l'orange et le rouge sont réservés aux alertes de couverture.

Lancement (API démarrée) :  streamlit run dashboard/app.py
"""

from __future__ import annotations

import math
import urllib.parse
import uuid
from datetime import date, datetime, time
from html import escape
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from transmobil.api import client

EMERALD = "#047857"
EMERALD_DARK = "#064E3B"
LONGER = "#EA580C"  # facteur qui allonge le trajet
SHORTER = "#2563EB"  # facteur qui le raccourcit
BADGES = {
    "ok": ("#F1F5F3", "#3D4B45"),
    "warn": ("#FFF7ED", "#9A3412"),
    "alert": ("#FEE2E2", "#991B1B"),
}

# Fond « à la WhatsApp » : petits dessins de transport (bus, arrêt, horloge, repère,
# route, ticket) répétés en motif très léger, pour ne pas gêner la lecture.
DOODLES = """<svg xmlns='http://www.w3.org/2000/svg' width='260' height='260' viewBox='0 0 260 260'>
<g fill='none' stroke='#047857' stroke-opacity='0.13' stroke-width='1.8' stroke-linecap='round'
 stroke-linejoin='round'>
<rect x='18' y='24' width='54' height='32' rx='7'/><path d='M18 40h54M30 24v16M46 24v16M60 24v16'/>
<circle cx='31' cy='58' r='4'/><circle cx='59' cy='58' r='4'/>
<path d='M168 20v44M160 64h16'/><circle cx='168' cy='22' r='9'/><path d='M164 22h8'/>
<circle cx='212' cy='112' r='15'/><path d='M212 103v9l6 5'/>
<path d='M58 150c0-11 8-19 17-19s17 8 17 19c0 13-17 28-17 28s-17-15-17-28z'/><circle cx='75' cy='150' r='5'/>
<path d='M116 230c20-26 52-26 76-4M126 218l4 4M146 208l3 5M166 206l1 6M184 212l-1 5'/>
<rect x='150' y='150' width='46' height='24' rx='4'/><path d='M180 150v24M158 159h14M158 166h10'/>
<rect x='8' y='206' width='40' height='22' rx='6'/>
<circle cx='17' cy='230' r='3'/><circle cx='39' cy='230' r='3'/>
<path d='M110 70l12-8 12 8M116 70v12h12V70'/>
</g></svg>"""
BACKGROUND = "data:image/svg+xml," + urllib.parse.quote(" ".join(DOODLES.split()))

st.set_page_config(page_title="TransMobil SA", page_icon="🚌", layout="wide")
st.markdown(
    f"""
<style>
[data-testid="stAppViewContainer"] {{background-color: #F6F8F7; background-image: url("{BACKGROUND}");}}
[data-testid="stHeader"] {{background: transparent;}}
</style>
""",
    unsafe_allow_html=True,
)
st.markdown(
    """
<style>
.block-container {padding-top: 1.5rem;}
.tm-header {background: #064E3B; color: #fff; border-radius: 14px; padding: 18px 28px;
  display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;}
.tm-header h1 {margin: 0; padding: 0; font-size: 26px; color: #fff;}
.tm-header p {margin: 2px 0 0; color: #A7F3D0; font-size: 14px;}
.tm-pill {background: rgba(255,255,255,.12); border-radius: 999px; padding: 6px 14px; font-size: 13px;}
.tm-card {background: #fff; border: 1px solid #DDE5E1; border-radius: 14px; padding: 18px 22px;}
.tm-tag {background: #ECFDF5; color: #065F46; font-weight: 600; font-size: 13px;
  padding: 3px 10px; border-radius: 6px;}
.tm-big {font-size: 56px; font-weight: 700; line-height: 1.1; color: #064E3B;}
.tm-badge {font-size: 13px; font-weight: 600; padding: 3px 10px; border-radius: 6px;}
.tm-alert {background: #FEF2F2; border: 1px solid #FECACA; color: #7F1D1D;
  border-radius: 12px; padding: 12px 18px; margin: 8px 0 14px;}
</style>
""",
    unsafe_allow_html=True,
)


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


# ---------------------------------------------------------------------------- En-tête
status, info = client.health()
if status == 200:
    dot, state = "#34D399", f"API en ligne · modèle {escape(str(info['model_version']))}"
else:
    dot, state = "#F87171", "API injoignable"
html(
    f"""<div class="tm-header"><div><h1>🚌 TransMobil SA</h1>
<p>Durées de trajet fiables, intervalles garantis à 90 %</p></div>
<span class="tm-pill"><span style="color:{dot}">●</span> {state}</span></div>"""
)
if status != 200:
    st.error(client.MSG_DOWN)

tab_trip, tab_cov, tab_chat = st.tabs(["Trajet", "Couverture", "Assistant"])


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


# --------------------------------------------------------------------------- Trajet
with tab_trip:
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
                    f"**Votre ligne : {escape(line_id)}, arrêt par arrêt** · "
                    f"{len(path) - 2} arrêts entre le départ et l'arrivée"
                )
                html(line_strip([names[s] for s in path]))
            with st.container(border=True):
                st.markdown("**Pourquoi cette durée ?**")
                code, expl = client.explain(pred["trip_id"])
                if code == 200:
                    st.altair_chart(factors_chart(expl["factors"]), use_container_width=True)
                    # Le résumé sous le graphique, pour vérifier sa lecture des barres.
                    longer, shorter = client.factor_summary(expl["factors"])
                    lines = [
                        f'<div style="margin:4px 0"><span style="color:{c}">■</span> {escape(t)}</div>'
                        for c, t in ((LONGER, longer), (SHORTER, shorter))
                        if t
                    ]
                    html(f"<div style='font-size:15px'><b>En résumé</b>{''.join(lines)}</div>")
                else:
                    st.info(f"Explication indisponible ({code}) : {expl.get('detail')}")

# ----------------------------------------------------------------------- Couverture
with tab_cov:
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
        zones = pd.DataFrame(
            {"bas": [client.TARGET, 0.6], "haut": [1.0, client.ALERT], "zone": ["ok", "alerte"]}
        )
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
            alt.layer(bands, lines, rule).resolve_scale(color="independent").properties(height=360),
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

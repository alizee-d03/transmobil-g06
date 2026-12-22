"""Apparence commune du tableau de bord (T25) : thème émeraude, fond à petits dessins, en-tête.

Le vert sert à la marque TransMobil ; l'orange et le rouge sont réservés aux alertes.
Utilisé par streamlit_app.py et par les pages Trajet et Couverture.
"""

from __future__ import annotations

import urllib.parse
from html import escape

import streamlit as st

from transmobil.api import client

EMERALD = "#047857"
EMERALD_DARK = "#064E3B"
LONGER = "#EA580C"  # facteur qui rallonge le trajet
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

CSS = """
<style>
[data-testid="stAppViewContainer"] {background-color: #F6F8F7; background-image: url("BACKGROUND_URL");}
[data-testid="stHeader"] {background: transparent;}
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
""".replace("BACKGROUND_URL", BACKGROUND)


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def setup() -> None:
    """Style et en-tête, appelés une fois par streamlit_app.py avant chaque page."""
    html(CSS)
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

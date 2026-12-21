"""Onglet chat (T25, partie B) : dialogue avec l'agent via POST /chat de l'API.

Chaque réponse garde la liste des outils appelés (nom, arguments, succès, durée),
affichée repliée sous la réponse pour montrer ce que l'agent a réellement fait.
"""

import json
import os
import uuid
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
SUGGESTIONS = {
    ":material/schedule: Durée d'un trajet": "Je pars de Parcelles U17 à 7h30, j'arrive à "
    "Place de l'Indépendance quand ?",
    ":material/compare_arrows: Comparer les lignes": "Quelle ligne est la plus sûre pour aller "
    "d'UCAD à Keur Massar à 8h ?",
    ":material/alarm: Départ au plus tard": "Je dois être à Diamniadio à 9h, je pars de Gare "
    "Petersen. À quelle heure partir au plus tard ?",
}


@st.cache_resource
def api_client() -> httpx.Client:
    # Un LLM local sur processeur peut mettre plusieurs minutes : délai large.
    return httpx.Client(base_url=API_URL, timeout=600)


def ask(message: str) -> dict[str, Any]:
    """Envoie le message à /chat ; renvoie la réponse, ou un message d'erreur lisible."""
    try:
        response = api_client().post(
            "/chat", json={"message": message, "session_id": st.session_state.chat_session_id}
        )
    except httpx.HTTPError as exc:
        return {"error": f"API injoignable à {API_URL} ({exc.__class__.__name__}). Lancez make serve."}
    if response.status_code != 200:
        return {"error": f"Erreur {response.status_code} : {response.json().get('detail', response.text)}"}
    body: dict[str, Any] = response.json()
    st.session_state.chat_session_id = body["session_id"]
    return body


def show_tool_calls(calls: list[dict[str, Any]]) -> None:
    if not calls:
        return
    failed = sum(not c["ok"] for c in calls)
    label = f"{len(calls)} appel(s) d'outil" + (f", dont {failed} en erreur" if failed else "")
    with st.status(label, type="compact", state="complete"):
        for c in calls:
            icon = ":material/check:" if c["ok"] else ":material/error:"
            verdict = "réussi" if c["ok"] else "erreur"
            with st.status(f"{icon} {c['name']} ({verdict})", type="step", state="complete"):
                st.code(json.dumps(c["arguments"], ensure_ascii=False, indent=2), language="json")
                st.caption(f"{c['latency_ms']:.0f} ms")


def new_conversation() -> None:
    st.session_state.chat_messages = []
    st.session_state.chat_session_id = None


if "chat_messages" not in st.session_state:
    new_conversation()

st.caption(
    "Les durées viennent du modèle LightGBM et des intervalles conformes (CQR) de l'API : "
    "l'agent n'invente aucun chiffre."
)
st.button("Nouvelle conversation", icon=":material/edit_square:", on_click=new_conversation, key="chat_new")

for msg in st.session_state.chat_messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            show_tool_calls(msg.get("tool_calls", []))
        if msg.get("error"):
            st.error(msg["content"], icon=":material/error:")
        else:
            st.markdown(msg["content"])

prompt = st.chat_input("Votre question sur un trajet TransMobil", submit_mode="disable", key="chat_prompt")

if not st.session_state.chat_messages:
    suggestions = st.empty()
    picked = suggestions.pills(
        "Exemples de questions", list(SUGGESTIONS), label_visibility="collapsed", key="chat_suggestions"
    )
    if picked:
        prompt = SUGGESTIONS[picked]
    if prompt:
        suggestions.empty()

if prompt:
    st.session_state.chat_messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("L'agent consulte les outils..."):
            body = ask(prompt)
    if "error" in body:
        reply = {"id": uuid.uuid4().hex, "role": "assistant", "content": body["error"], "error": True}
    else:
        reply = {
            "id": uuid.uuid4().hex,
            "role": "assistant",
            "content": body["answer"],
            "tool_calls": body["tool_calls"],
        }
    st.session_state.chat_messages.append(reply)
    st.rerun()

"""Tests du client LLM (sans réseau : httpx.post est remplacé)."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from transmobil.agent.llm import MistralClient, OllamaClient, make_llm, to_mistral_messages


def fake_post(status: int, body: dict[str, Any]) -> Any:
    def post(url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))

    return post


def test_make_llm_choisit_le_fournisseur(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test")
    assert isinstance(make_llm("mistral"), MistralClient)
    assert isinstance(make_llm("Ollama"), OllamaClient)
    with pytest.raises(ValueError):
        make_llm("inconnu")


def test_cle_manquante(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        MistralClient()


def test_identifiants_des_appels_d_outils() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "question"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "resolve_stop", "arguments": {"query": "A"}}},
                {"function": {"name": "resolve_stop", "arguments": {"query": "B"}}},
            ],
        },
        {"role": "tool", "tool_name": "resolve_stop", "content": "{}"},
        {"role": "tool", "tool_name": "resolve_stop", "content": "{}"},
    ]
    out = to_mistral_messages(messages)
    ids = [c["id"] for c in out[1]["tool_calls"]]
    assert [m["tool_call_id"] for m in out[2:]] == ids
    assert all(len(i) == 9 and i.isalnum() for i in ids)
    assert out[1]["tool_calls"][0]["function"]["arguments"] == '{"query": "A"}'


def test_reponse_avec_appel_d_outil(monkeypatch: pytest.MonkeyPatch) -> None:
    call = {"function": {"name": "resolve_stop", "arguments": '{"query": "Petersen"}'}}
    body = {"choices": [{"message": {"content": None, "tool_calls": [call]}}]}
    monkeypatch.setattr(httpx, "post", fake_post(200, body))
    turn = MistralClient(api_key="test").chat([{"role": "user", "content": "x"}], [])
    assert turn.text == ""
    assert turn.tool_calls[0].name == "resolve_stop"
    assert turn.tool_calls[0].arguments == {"query": "Petersen"}


@pytest.mark.parametrize(("status", "expected"), [(401, "refusée"), (402, "Experiment")])
def test_erreurs_de_compte_lisibles(monkeypatch: pytest.MonkeyPatch, status: int, expected: str) -> None:
    monkeypatch.setattr(httpx, "post", fake_post(status, {"message": "erreur"}))
    with pytest.raises(RuntimeError, match=expected):
        MistralClient(api_key="test").chat([{"role": "user", "content": "x"}], [])

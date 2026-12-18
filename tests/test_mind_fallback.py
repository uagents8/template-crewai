"""Mind first, then the agent's own key, then the "connect a model" answer.

The platform sets Mind's address on every agent, also in a workspace that never connected a
model there (or has no Mind at all). Before this, the template then sent every question to Mind,
retried it, and answered with mode "error" - even with a perfectly good key on the agent.

These tests use crewai's real OpenAI and Anthropic LLMs with a fake network (an httpx mock
transport, passed through crewai's own `client_params`), so what is checked is the real error
crewai raises for each answer Mind can give: no such address, no answer to the connection,
"route not found", "no backends available", a provider's own JSON error. Only the network is
fake.

The gateway (agentgateway) normalizes every provider's response to the OpenAI ``choices`` shape,
so the Anthropic gateway path uses the ``openai/`` litellm prefix and ``openai.OpenAI`` as the
SDK, while the direct-key path keeps ``anthropic/`` and ``anthropic.Anthropic`` (#3666).
"""

import anthropic
import httpx
import openai
import pytest
from fastapi.testclient import TestClient

import main

client = TestClient(main.app)

MIND_URL = "http://mind.example.internal:8080"
FINAL_ANSWER = "Thought: I now can give a great answer\nFinal Answer: Paris"

OPENAI_REPLY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-6-luna",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": FINAL_ANSWER}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
ANTHROPIC_REPLY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": FINAL_ANSWER}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


def _not_there(request):
    raise httpx.ConnectError("Name or service not known", request=request)


def _never_answers_the_connection(request):
    raise httpx.ConnectTimeout("timed out", request=request)


def _answers(status, *, text=None, body=None):
    def handler(request):
        if text is not None:
            return httpx.Response(status, text=text, headers={"content-type": "text/plain"})
        return httpx.Response(status, json=body)

    return handler


NO_MODEL_IN_MIND = {
    "no-mind": _not_there,
    "no-answer": _never_answers_the_connection,
    "route-not-found": _answers(404, text="route not found"),
    "no-backends": _answers(500, text="no backends available"),
}


class _Network:
    """Records which side was called: Mind, or the provider directly with the agent's own key."""

    def __init__(self, mind_handler, direct_handler):
        self.mind_handler = mind_handler
        self.direct_handler = direct_handler
        self.calls = []

    def _http_client(self, side, inner):
        def handler(request):
            self.calls.append(side)
            return inner(request)

        return httpx.Client(transport=httpx.MockTransport(handler))

    def install(self, monkeypatch, provider):
        """Keeps main._build_llm's own LLM, with its own settings, and only gives its provider
        client a fake network (crewai builds that client when the LLM is created)."""
        real_build = main._build_llm

        def build(mind_url=None):
            llm = real_build(mind_url)
            if isinstance(llm, main.StubLLM):
                return llm
            side, inner = ("mind", self.mind_handler) if mind_url else ("direct", self.direct_handler)
            if mind_url:
                sdk = openai.OpenAI
            else:
                sdk = anthropic.Anthropic if provider == "anthropic" else openai.OpenAI
            llm._client = sdk(
                base_url=llm.base_url,
                api_key=llm.api_key or "sk-own-key",
                max_retries=llm.max_retries,
                http_client=self._http_client(side, inner),
            )
            return llm

        monkeypatch.setattr(main, "_build_llm", build)


PROVIDERS = [
    pytest.param("openai", "OPENAI_API_KEY", OPENAI_REPLY, OPENAI_REPLY, id="openai"),
    pytest.param("anthropic", "ANTHROPIC_API_KEY", OPENAI_REPLY, ANTHROPIC_REPLY, id="anthropic"),
]


def _ask(monkeypatch, provider, *, mind_url=MIND_URL):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    if mind_url:
        monkeypatch.setenv("AGENTGATEWAY_BASE_URL", mind_url)
    return client.post("/ask", json={"question": "What is the capital of France?"}).json()


@pytest.mark.parametrize(("provider", "key_var", "gateway_reply", "direct_reply"), PROVIDERS)
@pytest.mark.parametrize("answer", NO_MODEL_IN_MIND)
def test_without_a_model_in_mind_the_agents_own_key_answers(
    monkeypatch, provider, key_var, gateway_reply, direct_reply, answer
):
    network = _Network(NO_MODEL_IN_MIND[answer], _answers(200, body=direct_reply))
    network.install(monkeypatch, provider)
    monkeypatch.setenv(key_var, "sk-own-key")

    body = _ask(monkeypatch, provider)

    assert body["mode"] == "model"
    assert body["answer"] == "Paris"
    assert network.calls[0] == "mind"
    assert "direct" in network.calls


@pytest.mark.parametrize(("provider", "key_var", "gateway_reply", "direct_reply"), PROVIDERS)
@pytest.mark.parametrize("answer", NO_MODEL_IN_MIND)
def test_without_a_model_in_mind_or_a_key_the_connect_a_model_answer_comes_back(
    monkeypatch, provider, key_var, gateway_reply, direct_reply, answer
):
    network = _Network(NO_MODEL_IN_MIND[answer], _answers(200, body=direct_reply))
    network.install(monkeypatch, provider)

    body = _ask(monkeypatch, provider)

    assert body["mode"] == "stub"
    assert body["answer"] == main.NO_KEY_MESSAGE
    assert set(network.calls) == {"mind"}


@pytest.mark.parametrize(("provider", "key_var", "gateway_reply", "direct_reply"), PROVIDERS)
def test_a_model_in_mind_answers_even_with_an_own_key_set(monkeypatch, provider, key_var, gateway_reply, direct_reply):
    network = _Network(_answers(200, body=gateway_reply), _answers(200, body=direct_reply))
    network.install(monkeypatch, provider)
    monkeypatch.setenv(key_var, "sk-own-key")

    body = _ask(monkeypatch, provider)

    assert body["mode"] == "gateway"
    assert body["answer"] == "Paris"
    assert set(network.calls) == {"mind"}


def test_a_providers_own_error_through_mind_is_an_error_not_a_fallback(monkeypatch):
    # An unknown MODEL_NAME: Mind has the model's provider, the provider says no. Falling back to
    # the agent's own key (or the "connect a model" answer) would hide what is actually wrong.
    unknown_model = {"error": {"message": "The model `x` does not exist", "type": "invalid_request_error"}}
    network = _Network(_answers(404, body=unknown_model), _answers(200, body=OPENAI_REPLY))
    network.install(monkeypatch, "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-own-key")

    body = _ask(monkeypatch, "openai")

    assert body["mode"] == "error"
    assert set(network.calls) == {"mind"}


def test_with_no_mind_address_the_own_key_is_used_directly(monkeypatch):
    network = _Network(_not_there, _answers(200, body=OPENAI_REPLY))
    network.install(monkeypatch, "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-own-key")

    body = _ask(monkeypatch, "openai", mind_url=None)

    assert body["mode"] == "model"
    assert set(network.calls) == {"direct"}


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"AGENTGATEWAY_BASE_URL": "http://a:8080"}, "http://a:8080"),
        (
            {"AGENTGATEWAY_BASE_URL": "http://a:8080", "AGENTGATEWAY_LLM_BASE_URL": "http://a:8080/agents/1"},
            "http://a:8080/agents/1",
        ),
        (
            {
                "AGENTGATEWAY_BASE_URL": "http://a:8080",
                "AGENTGATEWAY_LLM_BASE_URL": "http://a:8080/agents/1",
                "MIND_MODEL_BASE_URL": "http://a:8080/agents/1/",
            },
            "http://a:8080/agents/1",
        ),
        ({"MIND_MODEL_BASE_URL": "  "}, None),
        ({}, None),
    ],
)
def test_mind_url_prefers_the_model_address(monkeypatch, env, expected):
    # The model address carries the per-agent prefix an agent with masking on needs; the plain
    # address is the older name, still read so an agent from an older deploy keeps working.
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert main._mind_url() == expected


def test_the_no_key_answer_names_both_ways_to_get_a_model():
    assert "Mind" in main.NO_KEY_MESSAGE
    assert "OPENAI_API_KEY" in main.NO_KEY_MESSAGE

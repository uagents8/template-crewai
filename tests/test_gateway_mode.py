"""AGENTGATEWAY_BASE_URL (the Mind/Model Router connection) points the real crewai `LLM` at the
platform's own gateway instead of the provider's default base URL - checked here at
_build_llm() directly, without ever calling kickoff()/.call() (no real network call; crewai's
LLM only talks to the network when actually invoked).

The Anthropic cases need the native `anthropic` package (requirements-dev.txt, dev-only -
matches crewai's own "anthropic" extra pin) only because _build_llm's own probe import falls
back to StubLLM without it, the same as a missing key would - requirements.txt, what the
platform actually deploys, still doesn't install it; a customer who wants a real Anthropic
model, gateway or direct, still adds it themselves (see README.md)."""

from main import StubLLM, _build_llm, _mode_for

GATEWAY_BASE_URL = "http://workspace-gateway.uagents-mcp-abc.svc.cluster.local:8080"


def test_openai_gateway_points_the_llm_at_the_gateway(monkeypatch):
    monkeypatch.setenv("AGENTGATEWAY_BASE_URL", GATEWAY_BASE_URL)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm = _build_llm()
    assert not isinstance(llm, StubLLM)
    assert llm.base_url == f"{GATEWAY_BASE_URL}/providers/openai"
    assert _mode_for(llm) == "gateway"


def test_openai_direct_key_uses_the_provider_default_base(monkeypatch):
    monkeypatch.delenv("AGENTGATEWAY_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-direct-key")
    llm = _build_llm()
    assert not isinstance(llm, StubLLM)
    assert llm.base_url is None
    assert _mode_for(llm) == "model"


def test_anthropic_gateway_points_the_llm_at_the_gateway(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("AGENTGATEWAY_BASE_URL", GATEWAY_BASE_URL)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    llm = _build_llm()
    assert not isinstance(llm, StubLLM)
    assert llm.base_url == f"{GATEWAY_BASE_URL}/providers/anthropic"
    assert _mode_for(llm) == "gateway"


def test_anthropic_direct_key_uses_the_provider_default_base(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("AGENTGATEWAY_BASE_URL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-direct-key")
    llm = _build_llm()
    assert not isinstance(llm, StubLLM)
    assert llm.base_url is None
    assert _mode_for(llm) == "model"


def test_gateway_wins_even_with_a_direct_key_also_set(monkeypatch):
    monkeypatch.setenv("AGENTGATEWAY_BASE_URL", GATEWAY_BASE_URL)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-be-ignored-in-gateway-mode")
    llm = _build_llm()
    assert llm.base_url == f"{GATEWAY_BASE_URL}/providers/openai"
    assert _mode_for(llm) == "gateway"


def test_mode_for_a_stub_llm_is_stub():
    assert _mode_for(StubLLM()) == "stub"

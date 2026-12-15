"""Mind's address points the real crewai `LLM` at Mind instead of the provider's default base URL
- checked here at _build_llm() directly, without ever calling kickoff()/.call() (no real network
call; crewai's LLM only talks to the network when actually invoked). tests/test_mind_fallback.py
covers when Mind is used.

The Anthropic cases rely on the native `anthropic` package, which ships in requirements.txt (what
the platform deploys): _build_llm's own probe import would otherwise fall back to StubLLM, the
same as a missing key would."""

from main import StubLLM, _build_llm, _mode_for

GATEWAY_BASE_URL = "http://workspace-gateway.uagents-mcp-abc.svc.cluster.local:8080"


def test_openai_through_mind_points_the_llm_at_mind(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm = _build_llm(GATEWAY_BASE_URL)
    assert not isinstance(llm, StubLLM)
    assert llm.base_url == f"{GATEWAY_BASE_URL}/providers/openai"
    assert llm.max_retries == 0
    assert _mode_for(llm) == "gateway"


def test_openai_direct_key_uses_the_provider_default_base(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-direct-key")
    llm = _build_llm()
    assert not isinstance(llm, StubLLM)
    assert llm.base_url is None
    assert _mode_for(llm) == "model"


def test_anthropic_through_mind_points_the_llm_at_mind(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    llm = _build_llm(GATEWAY_BASE_URL)
    assert not isinstance(llm, StubLLM)
    assert llm.base_url == f"{GATEWAY_BASE_URL}/providers/anthropic"
    assert llm.max_retries == 0
    assert _mode_for(llm) == "gateway"


def test_anthropic_direct_key_uses_the_provider_default_base(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-direct-key")
    llm = _build_llm()
    assert not isinstance(llm, StubLLM)
    assert llm.base_url is None
    assert _mode_for(llm) == "model"


def test_with_no_key_and_no_mind_the_llm_is_the_stub(monkeypatch):
    assert isinstance(_build_llm(), StubLLM)


def test_mode_for_a_stub_llm_is_stub():
    assert _mode_for(StubLLM()) == "stub"

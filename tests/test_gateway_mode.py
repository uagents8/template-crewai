"""Mind's address points the real crewai `LLM` at Mind instead of the provider's default base URL
- checked here at _build_llm() directly, without ever calling kickoff()/.call() (no real network
call; crewai's LLM only talks to the network when actually invoked). tests/test_mind_fallback.py
covers when Mind is used.

The gateway normalises every provider's response to the OpenAI ``choices`` shape (#3666), so the
Anthropic gateway path uses an unprefixed model name (litellm's OpenAI protocol) instead of the
``anthropic/`` prefix.  The direct-key path still uses the native ``anthropic/`` prefix."""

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


def test_anthropic_through_mind_uses_openai_protocol(monkeypatch):
    """The gateway returns OpenAI-format responses for every provider, so the model string
    must NOT carry the ``anthropic/`` prefix (which tells litellm to expect Anthropic format)."""
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    llm = _build_llm(GATEWAY_BASE_URL)
    assert not isinstance(llm, StubLLM)
    assert llm.base_url == f"{GATEWAY_BASE_URL}/providers/anthropic"
    assert llm.max_retries == 0
    # crewai.LLM strips the prefix from `model` and picks the client from it - check the client.
    assert llm.provider == "openai"
    assert _mode_for(llm) == "gateway"


def test_anthropic_direct_key_uses_native_protocol(monkeypatch):
    """Direct-key path uses the ``anthropic/`` prefix so litellm sends Anthropic-format
    requests and expects Anthropic-format responses from the real Anthropic API."""
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-direct-key")
    llm = _build_llm()
    assert not isinstance(llm, StubLLM)
    assert llm.base_url is None
    # crewai.LLM strips the prefix from `model` and picks the client from it - check the client.
    assert llm.provider == "anthropic"
    assert _mode_for(llm) == "model"


def test_with_no_key_and_no_mind_the_llm_is_the_stub(monkeypatch):
    assert isinstance(_build_llm(), StubLLM)


def test_mode_for_a_stub_llm_is_stub():
    assert _mode_for(StubLLM()) == "stub"

"""A key set in the platform gives real model answers with no code change (the `anthropic` package
ships in requirements.txt; CrewAI talks to OpenAI itself), and a failed model call is answered,
not raised - before, a wrong key turned every question into a bare 500.

No network: the crew's model is swapped for one whose call() raises, the way a real
authentication error or timeout would."""

from pathlib import Path

import pytest
from crewai.llms.base_llm import BaseLLM
from fastapi.testclient import TestClient

import main

client = TestClient(main.app)


def _pins() -> set[str]:
    lines = Path(main.__file__).with_name("requirements.txt").read_text().splitlines()
    return {line.split("==")[0].lower() for line in lines if "==" in line and not line.startswith("#")}


def test_the_anthropic_package_ships_in_requirements_txt():
    # The platform installs requirements.txt only: without it, an Anthropic key set in the
    # platform got "the anthropic package is not in requirements.txt" instead of an answer.
    assert {"crewai", "anthropic"} <= _pins()


class AuthenticationError(Exception):
    """Stands in for the provider SDK's own error class: only its name reaches the answer."""


class _FailingLLM(BaseLLM):
    llm_type: str = "failing"

    def __init__(self) -> None:
        super().__init__(model="failing")

    def call(
        self,
        messages,
        tools=None,
        callbacks=None,
        available_functions=None,
        from_task=None,
        from_agent=None,
        response_model=None,
    ):
        raise AuthenticationError("Incorrect API key provided: sk-te****1234")

    def supports_function_calling(self) -> bool:
        return False


@pytest.mark.parametrize(("provider", "key_var"), [("openai", "OPENAI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY")])
def test_a_failed_model_call_is_answered_with_mode_error(monkeypatch, provider, key_var):
    monkeypatch.delenv("AGENTGATEWAY_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv(key_var, "sk-wrong")
    monkeypatch.setattr(main, "_build_llm", lambda mind_url=None: _FailingLLM())

    response = client.post("/ask", json={"question": "Why use a crew?"})

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "error"
    assert body["answer"] == main.MODEL_ERROR_MESSAGE.format(error="AuthenticationError")
    # The exception's own text (which can carry part of the key) never reaches the caller.
    assert "sk-" not in body["answer"]


def test_the_default_anthropic_model_is_a_current_one(monkeypatch):
    # claude-3-5-haiku-latest, the old default, was retired on 2026-02-19: every call with an
    # Anthropic key and no MODEL_NAME failed with "model not found".
    monkeypatch.delenv("AGENTGATEWAY_BASE_URL", raising=False)
    monkeypatch.delenv("MODEL_NAME", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert main.DEFAULT_ANTHROPIC_MODEL == "claude-haiku-5-5"
    assert main._build_llm().model.endswith(main.DEFAULT_ANTHROPIC_MODEL)

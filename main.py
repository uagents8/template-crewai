"""A CrewAI crew behind FastAPI - the uAgents8 "CrewAI" template.

Kept deliberately close to a small, proven two-agent crew shape. Both providers work with no code
change: CrewAI talks to OpenAI itself, and the `anthropic` package for the native Anthropic path
ships in requirements.txt.

  GET  /      health - the platform only checks that the port accepts connections
  POST /ask   {"question": "..."} -> {"question", "answer", "mode"}

Provider: set LLM_PROVIDER to "openai" (default) or "anthropic". Two ways to get a real model
for that provider, tried in this order on every question (see ask()):
  "gateway" - the workspace connected this provider in Mind (Mind -> AI Models). The platform
              sets Mind's address on every agent (see _mind_url()), so this template always
              tries Mind first; no key of any kind is read from this agent in this mode - Mind
              holds the real one and adds it to the request.
  "model"   - Mind has no model of this provider (or this workspace has no Mind), and the
              matching OPENAI_API_KEY / ANTHROPIC_API_KEY is set directly on this agent.
A model connected in Mind later is used from the next question on, without a redeploy. With
neither configured, the template still starts and answers - see NO_KEY_MESSAGE below, a
deliberately better first impression than refusing to boot. A configured model whose call fails
(a wrong or expired key, an unknown MODEL_NAME, a rate limit) is answered with mode "error" - see
MODEL_ERROR_MESSAGE - instead of a bare 500.

Make it yours: change the agents' roles and the tasks in build_crew().
"""

import logging
import os

# The crew sends anonymous usage data by default; this sample makes no outbound call of its own. Delete to keep it on.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")

import uvicorn  # noqa: E402
from crewai import LLM, Agent, Crew, Process, Task  # noqa: E402
from crewai.llms.base_llm import BaseLLM  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

AGENT_NAME = "template-crewai"

# The Anthropic model used when MODEL_NAME is unset. A retired model id fails every call, so keep
# this on a current model (https://platform.claude.com/docs/en/about-claude/models/overview).
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"

MODEL_ERROR_MESSAGE = (
    "The model call failed ({error}). Check the API key (or your Mind connection) and MODEL_NAME under "
    "Environment Variables - a changed variable needs a redeploy - or try again in a moment."
)

logger = logging.getLogger(AGENT_NAME)

NO_KEY_MESSAGE = (
    "Connect a model to see a real answer: connect one in Mind (AI Models, no redeploy needed), or set "
    'LLM_PROVIDER to "openai" or "anthropic" and the matching OPENAI_API_KEY or ANTHROPIC_API_KEY under '
    "Environment Variables (Sensitive on), then redeploy."
)


class StubLLM(BaseLLM):
    """Offline stand-in for a model, in the format a crew agent expects (a ReAct-style "Final Answer:" line -
    CrewAI's own task-output parsing extracts just that part, so callers never see this wrapper).
    Deterministic, no network: every agent in the crew gets the same `reason` whichever step it's on."""

    llm_type: str = "stub"
    reason: str = NO_KEY_MESSAGE

    def __init__(self, reason: str = NO_KEY_MESSAGE) -> None:
        super().__init__(model="stub")
        self.reason = reason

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
        return f"Thought: I now can give a great answer\nFinal Answer: {self.reason}"

    def supports_function_calling(self) -> bool:
        return False


# Mind's address for model calls - set by the platform, never by you, on every agent of a
# workspace. Set does NOT mean a model is connected there: a workspace that never connected one
# (or has no Mind at all) has the address too, which is why ask() treats "Mind has no model" as
# "try this agent's own key" rather than as an error. The first name is the current one; the
# other two are older names the platform still sets, read so an agent keeps working whichever
# one its deploy got.
_MIND_URL_VARS = ("MIND_MODEL_BASE_URL", "AGENTGATEWAY_LLM_BASE_URL", "AGENTGATEWAY_BASE_URL")

# "/providers/<provider>" is the fixed path each connected provider answers on - same for every
# workspace, not something you configure here. No API key of any kind is sent from this agent
# to Mind: Mind holds the real one and adds it server-side, so `api_key` below is a
# required-but-unused placeholder for crewai's own `LLM` constructor, never a credential.
_GATEWAY_PLACEHOLDER_KEY = "unused-gateway-injects-the-real-key"


def _mind_url() -> str | None:
    for name in _MIND_URL_VARS:
        value = os.environ.get(name, "").strip()
        if value:
            return value.rstrip("/")
    return None


def _build_llm(mind_url: str | None = None) -> BaseLLM:
    """The crew's model for LLM_PROVIDER ("openai", the default, or "anthropic"): the provider's
    model in Mind when `mind_url` is given, otherwise the matching key on this agent. Read fresh
    on every question (ask() builds the crew per question, not once at import). With no key, or
    the matching provider package missing, returns StubLLM instead of raising - the crew always
    starts and always answers. The Mind model does not retry (max_retries=0): with no model in
    Mind, the question falls through to the agent's own key at once."""
    provider = os.environ.get("LLM_PROVIDER", "openai").strip().lower()
    if provider == "anthropic":
        if not mind_url and not os.environ.get("ANTHROPIC_API_KEY"):
            return StubLLM(NO_KEY_MESSAGE)
        model_name = os.environ.get("MODEL_NAME", DEFAULT_ANTHROPIC_MODEL)
        if mind_url:
            # The gateway normalizes every provider's response to the OpenAI ``choices`` shape
            # (agentgateway v1.8's "Completions" route type).  The ``anthropic/`` prefix tells
            # litellm to expect Anthropic-format responses, which breaks.  ``openai/`` forces
            # the OpenAI protocol, matching the gateway's actual response.  The model name in
            # the request body is ignored anyway (pinned in the backend spec) (#3666).
            return LLM(
                model=f"openai/{model_name}",
                base_url=f"{mind_url}/providers/anthropic",
                api_key=_GATEWAY_PLACEHOLDER_KEY,
                max_retries=0,
            )
        try:
            import anthropic  # noqa: F401  (the native Anthropic path; ships in requirements.txt)
        except ImportError:
            return StubLLM(
                "The anthropic package is not installed - add it back to requirements.txt to use a real model."
            )
        return LLM(model=f"anthropic/{model_name}", max_tokens=4096)
    if not mind_url and not os.environ.get("OPENAI_API_KEY"):
        return StubLLM(NO_KEY_MESSAGE)
    model_name = os.environ.get("MODEL_NAME", "gpt-6-luna")
    if mind_url:
        return LLM(
            model=model_name,
            base_url=f"{mind_url}/providers/openai",
            api_key=_GATEWAY_PLACEHOLDER_KEY,
            max_retries=0,
        )
    return LLM(model=model_name)


def _mode_for(llm: BaseLLM) -> str:
    """ "stub"/"gateway"/"model" for a successful answer ("error" is set by ask() itself) - split out
    of ask() so a test can check it against an LLM object directly (base_url is only ever set by
    _build_llm's own Mind branches above, never by StubLLM or a direct-key LLM)."""
    if isinstance(llm, StubLLM):
        return "stub"
    if getattr(llm, "base_url", None):
        return "gateway"
    return "model"


# The plain-text answers Mind itself gives when it has nothing for this provider: no route for it
# ("route not found", 404) or a route left without a model ("no backends available"). A
# provider's own errors - an unknown MODEL_NAME, a wrong key - always come back as JSON.
_MIND_HAS_NO_MODEL_ANSWERS = {"route not found", "no backends available"}


def _mind_has_no_model(exc: BaseException) -> bool:
    """True when a call to Mind never reached a model: Mind is not there (the address does not
    resolve, refuses the connection or never answers it) or has no model of this provider
    connected. A timeout counts as "never answered": Mind ends a model call that runs longer
    than five minutes with an answer of its own, so the client's own ten-minute timeout only
    fires when Mind did not answer at all. CrewAI re-raises the provider's error as its
    own (ConnectionError, ValueError, or the same error with itself as the cause), so this looks
    through every cause and context."""
    chain, todo = [], [exc]
    while todo and len(chain) < 20:
        error = todo.pop(0)
        if error is None or any(error is seen for seen in chain):
            continue
        chain.append(error)
        todo += [error.__cause__, error.__context__]
    names = {cls.__name__ for error in chain for cls in type(error).__mro__}
    if "APIConnectionError" in names:  # also its subclass APITimeoutError
        return True
    return any(
        isinstance(getattr(error, "body", None), str) and error.body.strip().lower() in _MIND_HAS_NO_MODEL_ANSWERS
        for error in chain
    )


def build_crew(llm: BaseLLM) -> Crew:
    researcher = Agent(
        role="researcher",
        goal="List the key points a good answer to the question needs",
        backstory="You collect the facts that matter and leave out the rest.",
        llm=llm,
        allow_delegation=False,
    )
    writer = Agent(
        role="writer",
        goal="Write a short, clear answer from the researcher's key points",
        backstory="You write for busy readers: two or three sentences, no filler.",
        llm=llm,
        allow_delegation=False,
    )
    research = Task(
        description="Question: {question}\nList the key points a good answer needs.",
        expected_output="A short list of key points.",
        agent=researcher,
    )
    write = Task(
        description="Question: {question}\nUsing the key points, write a short answer.",
        expected_output="An answer of at most three sentences.",
        agent=writer,
        context=[research],
    )
    return Crew(agents=[researcher, writer], tasks=[research, write], process=Process.sequential, verbose=False)


app = FastAPI(title=AGENT_NAME)


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=500)


@app.get("/")
def index() -> dict[str, str]:
    """A friendly status route. The platform does not call it: its check is that the port accepts connections."""
    return {"status": "ok", "agent": AGENT_NAME}


def _answer(question: str, llm: BaseLLM) -> dict[str, str]:
    result = build_crew(llm).kickoff(inputs={"question": question})
    return {"question": question, "answer": result.raw, "mode": _mode_for(llm)}


def _error(question: str, exc: Exception) -> dict[str, str]:
    # Raised, a failed model call turned every question into a bare 500. The exception goes to
    # the agent's logs, never into the answer (its text can name the request or part of the key).
    logger.error("crew run failed", exc_info=exc)
    return {"question": question, "answer": MODEL_ERROR_MESSAGE.format(error=type(exc).__name__), "mode": "error"}


@app.post("/ask")
def ask(body: Ask) -> dict[str, str]:
    """Mind first, then this agent's own key, then StubLLM."""
    mind_url = _mind_url()
    if mind_url:
        try:
            return _answer(body.question, _build_llm(mind_url))
        except Exception as exc:
            if not _mind_has_no_model(exc):
                return _error(body.question, exc)
            logger.info("Mind has no model of this provider; trying this agent's own key")
    try:
        return _answer(body.question, _build_llm())
    except Exception as exc:
        return _error(body.question, exc)


if __name__ == "__main__":
    # The platform sets PORT; listen on all interfaces, not just localhost.
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))

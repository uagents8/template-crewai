"""A CrewAI crew behind FastAPI - the uAgents8 "CrewAI" template.

Kept deliberately close to a small, proven two-agent crew shape. Both providers work with no code
change: CrewAI talks to OpenAI itself, and the `anthropic` package for the native Anthropic path
ships in requirements.txt.

  GET  /      health - the platform only checks that the port accepts connections
  POST /ask   {"question": "..."} -> {"question", "answer", "mode"}

Provider: set LLM_PROVIDER to "openai" (default) or "anthropic". Two ways to get a real model
for that provider, checked in this order (AGENTGATEWAY_BASE_URL first - a platform-injected env
var a directly-set key can never accidentally override):
  "gateway" - the workspace connected this provider through Mind (Settings -> Mind -> "Route to
              an AI model"). AGENTGATEWAY_BASE_URL is then set automatically; no key of any kind
              is read from this agent in this mode - the platform's own gateway holds and
              injects the real one.
  "model"   - the matching OPENAI_API_KEY / ANTHROPIC_API_KEY was set directly on this agent,
              no Mind connection involved.
With neither configured, the template still starts and answers - see NO_KEY_MESSAGE below, a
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
    "Add your API key to see a real answer: set LLM_PROVIDER to \"openai\" or \"anthropic\" and the "
    "matching OPENAI_API_KEY or ANTHROPIC_API_KEY under Environment Variables (Sensitive on), then redeploy."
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


# AGENTGATEWAY_BASE_URL - set by the platform, never by you, whenever this workspace has
# connected this provider through Mind (Settings -> Mind -> "Route to an AI model").
# "/providers/<provider>" is the fixed path that provider's own HTTPRoute listens on - same
# convention for every workspace, not something you configure here. No API key of any kind is
# sent from this agent in gateway mode: the platform's own gateway holds the real one and
# injects it server-side, so `api_key` below is a required-but-unused placeholder for crewai's
# own `LLM` constructor, never a credential.
_GATEWAY_PLACEHOLDER_KEY = "unused-gateway-injects-the-real-key"


def _build_llm() -> BaseLLM:
    """LLM_PROVIDER ("openai", the default, or "anthropic"), then AGENTGATEWAY_BASE_URL (a Mind
    connection) or the matching direct key, read fresh on every call (build_crew() below is
    called once per request, not once at import) - the same "re-read on every request"
    behaviour template-langgraph's respond() already has. With neither configured, or the
    matching provider package missing, returns StubLLM instead of raising - the crew always
    starts and always answers."""
    gateway_url = os.environ.get("AGENTGATEWAY_BASE_URL")
    provider = os.environ.get("LLM_PROVIDER", "openai").strip().lower()
    if provider == "anthropic":
        if not gateway_url and not os.environ.get("ANTHROPIC_API_KEY"):
            return StubLLM(NO_KEY_MESSAGE)
        try:
            import anthropic  # noqa: F401  (the native Anthropic path; ships in requirements.txt)
        except ImportError:
            return StubLLM(
                "The anthropic package is not installed - add it back to requirements.txt to use a real model."
            )
        model = f"anthropic/{os.environ.get('MODEL_NAME', DEFAULT_ANTHROPIC_MODEL)}"
        if gateway_url:
            # max_tokens is required for every Anthropic model, gateway or direct.
            return LLM(
                model=model,
                max_tokens=4096,
                base_url=f"{gateway_url}/providers/anthropic",
                api_key=_GATEWAY_PLACEHOLDER_KEY,
            )
        return LLM(model=model, max_tokens=4096)
    if not gateway_url and not os.environ.get("OPENAI_API_KEY"):
        return StubLLM(NO_KEY_MESSAGE)
    model_name = os.environ.get("MODEL_NAME", "gpt-4o-mini")
    if gateway_url:
        return LLM(model=model_name, base_url=f"{gateway_url}/providers/openai", api_key=_GATEWAY_PLACEHOLDER_KEY)
    return LLM(model=model_name)


def _mode_for(llm: BaseLLM) -> str:
    """"stub"/"gateway"/"model" for a successful answer ("error" is set by ask() itself) - split out
    of ask() so a test can check it against an LLM object directly (base_url is only ever set by
    _build_llm's own gateway branches above, never by StubLLM or a direct-key LLM)."""
    if isinstance(llm, StubLLM):
        return "stub"
    if getattr(llm, "base_url", None):
        return "gateway"
    return "model"


def build_crew() -> Crew:
    llm = _build_llm()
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


@app.post("/ask")
def ask(body: Ask) -> dict[str, str]:
    crew = build_crew()
    try:
        result = crew.kickoff(inputs={"question": body.question})
    except Exception as exc:
        # Raised, a failed model call turned every question into a bare 500. The exception goes to
        # the agent's logs, never into the answer (its text can name the request or part of the key).
        logger.exception("crew run failed")
        answer = MODEL_ERROR_MESSAGE.format(error=type(exc).__name__)
        return {"question": body.question, "answer": answer, "mode": "error"}
    mode = _mode_for(crew.agents[0].llm)
    return {"question": body.question, "answer": result.raw, "mode": mode}


if __name__ == "__main__":
    # The platform sets PORT; listen on all interfaces, not just localhost.
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))

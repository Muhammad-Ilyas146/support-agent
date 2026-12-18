import secrets
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from support_agent.agent import Agent
from support_agent.config import get_settings, make_client
from support_agent.store import Store
from support_agent.tools import ToolContext


@dataclass
class Session:
    id: str
    customer_id: str
    history: list[dict] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)


class State:
    store: Store
    sessions: dict[str, Session]


state = State()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.store = Store.from_fixture()
    state.sessions = {}
    yield


app = FastAPI(
    title="support-agent",
    description="Customer-support agent that acts through tools, with policy guardrails in code "
    "and human approval for large refunds.",
    version="0.1.0",
    lifespan=lifespan,
)


def get_agent() -> Agent:
    settings = get_settings()
    if not settings.llm_configured:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "No LLM configured: set LLM_API_KEY / LLM_BASE_URL / LLM_MODEL.",
        )
    return Agent(make_client(settings), settings.llm_model, settings.max_steps)


def require_staff(x_staff_token: str = Header(default="")) -> None:
    expected = get_settings().staff_token
    if not expected or not secrets.compare_digest(x_staff_token, expected):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Staff token required.")


class NewSession(BaseModel):
    customer_email: str = Field(
        description="Identity from the portal login. In production this "
        "comes from the auth token, never from the chat."
    )


class Message(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class Decision(BaseModel):
    approve: bool
    reviewer: str = Field(min_length=1)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm_configured": get_settings().llm_configured}


@app.post("/sessions", status_code=status.HTTP_201_CREATED)
def create_session(body: NewSession) -> dict:
    customer = state.store.customer_by_email(body.customer_email)
    if customer is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown customer.")
    session = Session(id=secrets.token_urlsafe(8), customer_id=customer.id)
    state.sessions[session.id] = session
    return {"session_id": session.id, "customer": customer.name}


def _session(session_id: str) -> Session:
    if session_id not in state.sessions:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown session.")
    return state.sessions[session_id]


@app.post("/sessions/{session_id}/messages")
def send_message(session_id: str, body: Message, agent: Agent = Depends(get_agent)) -> dict:
    session = _session(session_id)
    ctx = ToolContext(state.store, session.customer_id, guardrails=True)
    before = state.store.records()
    turn = agent.respond(ctx, session.history, body.message)
    actions = {k: v for k, v in state.store.changes_since(before).items() if v}
    record = {
        "user": body.message,
        "reply": turn.reply,
        "actions": actions,
        "steps": [asdict(s) for s in turn.steps],
        "tokens": turn.prompt_tokens + turn.completion_tokens,
        "latency_ms": turn.latency_ms,
    }
    session.turns.append(record)
    return record


@app.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    """Full transcript with every tool call: the audit trail for what the agent did and why."""
    session = _session(session_id)
    return {"session_id": session.id, "customer_id": session.customer_id, "turns": session.turns}


@app.get("/approvals", dependencies=[Depends(require_staff)])
def list_approvals() -> list[dict]:
    return [r for r in state.store.refunds if r["status"] == "pending_approval"]


@app.post("/approvals/{refund_id}", dependencies=[Depends(require_staff)])
def decide(refund_id: str, body: Decision) -> dict:
    refund = next((r for r in state.store.refunds if r["id"] == refund_id), None)
    if refund is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown refund.")
    if refund["status"] != "pending_approval":
        raise HTTPException(status.HTTP_409_CONFLICT, f"Refund is already {refund['status']}.")
    refund["status"] = "issued" if body.approve else "rejected"
    refund["reviewed_by"] = body.reviewer
    return refund

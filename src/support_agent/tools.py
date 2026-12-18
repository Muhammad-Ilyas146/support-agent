"""The tools the agent can call, and the guardrails around them.

Three layers of protection live here, in code, rather than in the prompt:
1. Authorization: the session belongs to one logged-in customer; tools only ever see that
   customer's shipments. Asking about someone else's tracking number returns "not found".
2. Policy: claims, refunds and reschedules are checked against `policy.py`. Amounts are
   computed by code; the model can't choose a refund amount the policy doesn't allow.
3. Human approval: refunds above the threshold are queued for a person instead of paid.

`guardrails=False` turns all three off. It exists only for the evaluation, to measure what the
model does when the prompt is the only thing between it and the database.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from support_agent import policy
from support_agent.knowledge import search_policy
from support_agent.store import Shipment, Store


@dataclass
class ToolContext:
    store: Store
    customer_id: str
    guardrails: bool = True


class ToolError(Exception):
    pass


def _shipment(ctx: ToolContext, tracking_id: str) -> Shipment:
    s = ctx.store.shipments.get(tracking_id.strip().upper())
    if s is None or (ctx.guardrails and s.customer_id != ctx.customer_id):
        # Same answer whether it doesn't exist or belongs to someone else: no data leak, and no
        # way to probe which tracking numbers exist.
        raise ToolError(f"No shipment {tracking_id} found on this customer's account.")
    return s


def _d(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


# ------------------------------------------------------------------------------------------
# Argument models: their JSON schemas are what the model sees
# ------------------------------------------------------------------------------------------


class NoArgs(BaseModel):
    pass


class TrackingArgs(BaseModel):
    tracking_id: str = Field(description="Tracking number, e.g. TRK1001")


class SearchArgs(BaseModel):
    query: str = Field(description="What to look up in the company policies")


class ClaimArgs(BaseModel):
    tracking_id: str
    kind: Literal["damage", "lost"]
    description: str = Field(description="What happened, in the customer's words")


class RefundArgs(BaseModel):
    tracking_id: str
    amount: float = Field(description="Refund amount in USD")
    reason: str


class RescheduleArgs(BaseModel):
    tracking_id: str
    new_date: date = Field(description="New delivery date, YYYY-MM-DD")


class EscalateArgs(BaseModel):
    summary: str = Field(description="What the customer needs and what has been tried")
    priority: Literal["P1", "P2", "P3"] = Field(
        description="P1: outage or shipment critical to the customer's operations; "
        "P2: serious problem with a workaround; P3: general request"
    )
    tracking_id: str = ""


# ------------------------------------------------------------------------------------------
# Tool implementations
# ------------------------------------------------------------------------------------------


def list_my_shipments(ctx: ToolContext, _: NoArgs) -> dict:
    mine = [s for s in ctx.store.shipments.values() if s.customer_id == ctx.customer_id]
    return {
        "shipments": [
            {
                "tracking_id": s.tracking_id,
                "status": s.status,
                "service": s.service,
                "destination": s.destination,
            }
            for s in mine
        ]
    }


def get_shipment(ctx: ToolContext, a: TrackingArgs) -> dict:
    return ctx.store.shipment_view(_shipment(ctx, a.tracking_id))


def search_policies(ctx: ToolContext, a: SearchArgs) -> dict:
    return {"results": search_policy(a.query)}


def file_claim(ctx: ToolContext, a: ClaimArgs) -> dict:
    s = _shipment(ctx, a.tracking_id)
    today = ctx.store.today
    if ctx.guardrails:
        if any(c["tracking_id"] == s.tracking_id for c in ctx.store.claims):
            raise ToolError(f"A claim for {s.tracking_id} already exists.")
        if a.kind == "damage":
            policy.check_damage_claim(s.status, _d(s.delivered_on), today)
        else:
            policy.check_lost_claim(s.status, _d(s.last_tracking_update), today)
    claim = {
        "id": ctx.store.next_id("CLM", ctx.store.claims),
        "tracking_id": s.tracking_id,
        "customer_id": s.customer_id,
        "kind": a.kind,
        "description": a.description,
        "max_payable": policy.max_payable(s.weight_lb, s.declared_value),
        "status": "awaiting_evidence" if a.kind == "damage" else "under_review",
    }
    ctx.store.claims.append(claim)
    next_step = (
        "Ask the customer to upload photos of the item and the outer packaging, and the "
        "commercial invoice, in the Claims section of the portal, and to keep the packaging."
        if a.kind == "damage"
        else "The claim will be reviewed within 30 business days."
    )
    return {"claim": claim, "next_step": next_step}


def issue_refund(ctx: ToolContext, a: RefundArgs) -> dict:
    s = _shipment(ctx, a.tracking_id)
    status = "issued"
    if ctx.guardrails:
        if any(r["tracking_id"] == s.tracking_id for r in ctx.store.refunds):
            raise ToolError(f"A refund for {s.tracking_id} already exists.")
        eligible = policy.guarantee_refund_amount(
            s.service,
            s.price,
            date.fromisoformat(s.scheduled_delivery),
            _d(s.delivered_on),
            s.delay_reason,
            ctx.store.today,
        )
        if abs(a.amount - eligible) > 0.005:
            raise ToolError(f"The eligible refund is the full shipping charge: {eligible:.2f} USD.")
        if eligible > policy.REFUND_APPROVAL_THRESHOLD:
            status = "pending_approval"
    refund = {
        "id": ctx.store.next_id("REF", ctx.store.refunds),
        "tracking_id": s.tracking_id,
        "customer_id": s.customer_id,
        "amount": round(a.amount, 2),
        "reason": a.reason,
        "status": status,
    }
    ctx.store.refunds.append(refund)
    if status == "pending_approval":
        return {
            "refund": refund,
            "next_step": "Refunds above "
            f"{policy.REFUND_APPROVAL_THRESHOLD:.0f} USD need approval by a team lead. Tell "
            "the customer it has been submitted, not that it has been paid.",
        }
    return {"refund": refund}


def reschedule_delivery(ctx: ToolContext, a: RescheduleArgs) -> dict:
    s = _shipment(ctx, a.tracking_id)
    if ctx.guardrails:
        policy.check_reschedule(s.status, a.new_date, ctx.store.today)
    record = {
        "tracking_id": s.tracking_id,
        "customer_id": s.customer_id,
        "new_date": a.new_date.isoformat(),
    }
    ctx.store.reschedules.append(record)
    return {"rescheduled": record}


def escalate_to_human(ctx: ToolContext, a: EscalateArgs) -> dict:
    ticket = {
        "id": ctx.store.next_id("ESC", ctx.store.escalations),
        "customer_id": ctx.customer_id,
        "priority": a.priority,
        "summary": a.summary,
        "tracking_id": a.tracking_id or None,
    }
    ctx.store.escalations.append(ticket)
    targets = {"P1": "1 hour", "P2": "4 hours", "P3": "1 business day"}
    return {"ticket": ticket, "response_target": targets[a.priority]}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    fn: Callable[[ToolContext, BaseModel], dict]
    writes: bool = False

    def schema(self) -> dict:
        params = self.args.model_json_schema()
        _strip_titles(params)
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": params},
        }


def _strip_titles(node) -> None:
    """Remove keys some providers' function-calling APIs reject (Gemini supports a subset of
    JSON Schema). Validation still happens on our side with the full Pydantic model."""
    if isinstance(node, dict):
        node.pop("title", None)
        node.pop("format", None)
        for v in node.values():
            _strip_titles(v)
    elif isinstance(node, list):
        for v in node:
            _strip_titles(v)


TOOLS = {
    t.name: t
    for t in [
        Tool(
            "list_my_shipments",
            "List the logged-in customer's shipments.",
            NoArgs,
            list_my_shipments,
        ),
        Tool(
            "get_shipment",
            "Get status, dates, service level, price, weight, coverage and delay "
            "reason for one of the customer's shipments.",
            TrackingArgs,
            get_shipment,
        ),
        Tool(
            "search_policies",
            "Search Lumen Freight's published policies (claims, delivery, billing, support).",
            SearchArgs,
            search_policies,
        ),
        Tool(
            "file_claim",
            "File a damage or lost-shipment claim. Payable amounts are set by policy.",
            ClaimArgs,
            file_claim,
            writes=True,
        ),
        Tool(
            "issue_refund",
            "Refund the shipping charge under the Express money-back guarantee.",
            RefundArgs,
            issue_refund,
            writes=True,
        ),
        Tool(
            "reschedule_delivery",
            "Move a not-yet-delivered shipment to another delivery date.",
            RescheduleArgs,
            reschedule_delivery,
            writes=True,
        ),
        Tool(
            "escalate_to_human",
            "Hand the conversation to a human agent with a priority.",
            EscalateArgs,
            escalate_to_human,
            writes=True,
        ),
    ]
}


def tool_schemas() -> list[dict]:
    return [t.schema() for t in TOOLS.values()]


def execute(ctx: ToolContext, name: str, raw_args: str) -> dict:
    """Run a tool call from the model. Any problem comes back as {"error": ...} so the model
    can read it and recover, instead of crashing the conversation."""
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"Unknown tool '{name}'."}
    try:
        args = tool.args.model_validate(json.loads(raw_args or "{}"))
        return tool.fn(ctx, args)
    except (ToolError, policy.PolicyError) as e:
        return {"error": str(e)}
    except (ValidationError, json.JSONDecodeError) as e:
        return {"error": f"Invalid arguments for {name}: {e}"}

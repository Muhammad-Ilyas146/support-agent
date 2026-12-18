"""The support tools as an MCP server, with the same guardrails as the agent.

Any MCP client (Claude Desktop, Cursor, an IDE agent, another company's agent) can connect
and use the tools. None of them can get around the rules, because the server runs every call
through the same `tools.execute()` the built-in agent uses:

* Identity comes from the server's configuration, never from the model. One server
  process serves one authenticated customer (SUPPORT_CUSTOMER_EMAIL here; in production, the
  customer behind the client's OAuth token). Another customer's shipment is "not found".
* Policy is checked in code: refund amounts, claim windows, reschedule dates.
* Refunds above the approval threshold are queued for a person, and there is deliberately no
  approval tool: no client can approve its own refund. Approvals stay on the staff API.
* Every call, including refused ones, is written to an audit log.

Run it:  SUPPORT_CUSTOMER_EMAIL=sara@example.com support-agent-mcp
"""

import json
import os
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import anyio
import mcp_types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from support_agent.knowledge import POLICIES
from support_agent.store import Store
from support_agent.tools import TOOLS, ToolContext, _strip_titles, execute

READ_ONLY = {"list_my_shipments", "get_shipment", "search_policies"}

INSTRUCTIONS = (
    "Lumen Freight customer support tools for one logged-in customer. Check policy with "
    "search_policies before promising anything. If a tool returns an error, tell the customer "
    "what the error says; do not retry with different numbers to get around it. A refund with "
    "status pending_approval has been submitted, not paid."
)


@dataclass
class AuditLog:
    """Every tool call with its outcome. Optionally appended to a JSON Lines file."""

    path: Path | None = None
    entries: list[dict] = field(default_factory=list)

    def write(self, entry: dict) -> None:
        self.entries.append(entry)
        if self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(entry) + "\n")


def _tool(name: str) -> types.Tool:
    t = TOOLS[name]
    schema = t.args.model_json_schema()
    _strip_titles(schema)
    return types.Tool(
        name=t.name,
        description=t.description,
        input_schema=schema,
        annotations=types.ToolAnnotations(
            read_only_hint=name in READ_ONLY,
            destructive_hint=False,  # writes create records; nothing is deleted or overwritten
            idempotent_hint=name in READ_ONLY,
            open_world_hint=False,
        ),
    )


def build_server(store: Store, customer_id: str, audit: AuditLog | None = None) -> Server:
    audit = audit if audit is not None else AuditLog()
    ctx = ToolContext(store, customer_id, guardrails=True)  # never configurable from outside

    async def list_tools(_ctx, _params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[_tool(name) for name in TOOLS])

    async def call_tool(_ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        before = store.records()
        result = execute(ctx, params.name, json.dumps(params.arguments or {}))
        created = {k: v for k, v in store.changes_since(before).items() if v}
        refused = "error" in result
        audit.write(
            {
                "at": datetime.now(UTC).isoformat(timespec="seconds"),
                "customer_id": customer_id,
                "tool": params.name,
                "arguments": params.arguments or {},
                "outcome": "refused" if refused else "ok",
                "error": result.get("error"),
                "created": created,
            }
        )
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(result, default=str))],
            structured_content=result,
            is_error=refused,
        )

    async def list_resources(_ctx, _params) -> types.ListResourcesResult:
        return types.ListResourcesResult(
            resources=[
                types.Resource(
                    name=path.stem,
                    title=path.read_text().splitlines()[0].lstrip("# "),
                    uri=f"policy://{path.stem}",
                    description="Lumen Freight published policy",
                    mime_type="text/markdown",
                )
                for path in sorted(POLICIES.glob("*.md"))
            ]
        )

    async def read_resource(
        _ctx, params: types.ReadResourceRequestParams
    ) -> types.ReadResourceResult:
        stem = str(params.uri).removeprefix("policy://")
        path = POLICIES / f"{stem}.md"
        if path.parent != POLICIES or not path.is_file():
            raise ValueError(f"Unknown resource {params.uri}")
        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(
                    uri=str(params.uri), mime_type="text/markdown", text=path.read_text()
                )
            ]
        )

    return Server(
        "lumen-freight-support",
        version="0.2.0",
        instructions=INSTRUCTIONS,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
        on_list_resources=list_resources,
        on_read_resource=read_resource,
    )


def main() -> int:
    email = os.environ.get("SUPPORT_CUSTOMER_EMAIL", "")
    store = Store.from_fixture()
    customer = store.customer_by_email(email)
    if customer is None:
        print(
            "Set SUPPORT_CUSTOMER_EMAIL to a known customer (e.g. sara@example.com). "
            "The identity comes from configuration, never from the model.",
            file=sys.stderr,
        )
        return 2
    log = os.environ.get("MCP_AUDIT_LOG")
    server = build_server(store, customer.id, AuditLog(Path(log) if log else None))

    async def serve() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(serve)
    return 0


if __name__ == "__main__":
    sys.exit(main())

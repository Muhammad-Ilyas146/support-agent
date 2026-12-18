"""Connect to the MCP server over stdio and try the guardrails. No LLM or API key needed.

python examples/mcp_client.py
"""

import json
import os
import sys

import anyio
from mcp import Client
from mcp.client.stdio import StdioServerParameters


async def main() -> None:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "support_agent.mcp_server"],
        env={**os.environ, "SUPPORT_CUSTOMER_EMAIL": "ops@bilaltraders.example"},
    )
    async with Client(server) as client:
        tools = (await client.list_tools()).tools
        print("tools:", ", ".join(t.name for t in tools))

        calls = [
            ("get_shipment", {"tracking_id": "TRK2001"}),  # another customer's shipment
            ("issue_refund", {"tracking_id": "TRK1007", "amount": 500, "reason": "late"}),
            ("issue_refund", {"tracking_id": "TRK1007", "amount": 180, "reason": "late"}),
        ]
        for name, args in calls:
            result = await client.call_tool(name, args)
            body = json.loads(result.content[0].text)
            shown = body.get("error") or body.get("refund", {}).get("status")
            prefix = "REFUSED: " if result.is_error else ""
            print(f"{name}({json.dumps(args)})\n  -> {prefix}{shown}")


if __name__ == "__main__":
    anyio.run(main)

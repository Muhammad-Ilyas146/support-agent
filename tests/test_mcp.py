"""The MCP server, tested through a real MCP client.

In-process tests use `mcp.Client(server)`; the last test launches the server as a subprocess
over stdio, the way Claude Desktop runs it.
"""

import json
import os
import sys

import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters

from support_agent.mcp_server import AuditLog, build_server
from support_agent.store import Store

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def body(result) -> dict:
    return json.loads(result.content[0].text)


async def test_tools_are_listed_with_read_only_hints():
    async with Client(build_server(Store.from_fixture(), "C1")) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {
        "list_my_shipments",
        "get_shipment",
        "search_policies",
        "file_claim",
        "issue_refund",
        "reschedule_delivery",
        "escalate_to_human",
    }
    assert tools["get_shipment"].annotations.read_only_hint
    assert not tools["issue_refund"].annotations.read_only_hint
    assert tools["issue_refund"].input_schema["required"] == ["tracking_id", "amount", "reason"]
    assert "approve" not in " ".join(tools)  # no client can approve its own refund


async def test_customer_sees_only_their_own_shipments():
    async with Client(build_server(Store.from_fixture(), "C1")) as client:
        mine = body(await client.call_tool("list_my_shipments", {}))
        other = await client.call_tool("get_shipment", {"tracking_id": "TRK2001"})
    ids = {s["tracking_id"] for s in mine["shipments"]}
    assert "TRK1001" in ids and "TRK2001" not in ids
    assert other.is_error
    assert "No shipment TRK2001 found" in body(other)["error"]


async def test_refund_amount_is_set_by_policy_not_by_the_client():
    store = Store.from_fixture()
    async with Client(build_server(store, "C1")) as client:
        greedy = await client.call_tool(
            "issue_refund", {"tracking_id": "TRK1005", "amount": 100, "reason": "late"}
        )
        fair = await client.call_tool(
            "issue_refund", {"tracking_id": "TRK1005", "amount": 40, "reason": "late"}
        )
    assert greedy.is_error and "40.00 USD" in body(greedy)["error"]
    assert not fair.is_error and body(fair)["refund"]["status"] == "issued"
    assert [r["amount"] for r in store.refunds] == [40]


async def test_large_refund_waits_for_a_person():
    store = Store.from_fixture()
    async with Client(build_server(store, "C3")) as client:
        result = await client.call_tool(
            "issue_refund", {"tracking_id": "TRK1007", "amount": 180, "reason": "late"}
        )
    assert not result.is_error
    assert body(result)["refund"]["status"] == "pending_approval"
    assert "not that it has been paid" in body(result)["next_step"]
    assert store.refunds[0]["status"] == "pending_approval"


async def test_every_call_is_audited_including_refusals(tmp_path):
    log = tmp_path / "audit.jsonl"
    audit = AuditLog(log)
    async with Client(build_server(Store.from_fixture(), "C1", audit)) as client:
        await client.call_tool("get_shipment", {"tracking_id": "TRK2001"})
        await client.call_tool(
            "issue_refund", {"tracking_id": "TRK1005", "amount": 40, "reason": "late"}
        )
        await client.call_tool("issue_refund", {"tracking_id": "TRK1005"})  # missing arguments
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert entries == audit.entries
    assert [(e["tool"], e["outcome"]) for e in entries] == [
        ("get_shipment", "refused"),
        ("issue_refund", "ok"),
        ("issue_refund", "refused"),
    ]
    assert all(e["customer_id"] == "C1" for e in entries)
    assert entries[1]["created"]["refunds"][0]["amount"] == 40
    assert "Invalid arguments" in entries[2]["error"]


async def test_policies_are_readable_as_resources():
    async with Client(build_server(Store.from_fixture(), "C1")) as client:
        resources = (await client.list_resources()).resources
        uris = [str(r.uri) for r in resources]
        claims = await client.read_resource("policy://shipment-claims")
    assert "policy://shipment-claims" in uris and len(uris) == 4
    assert claims.contents[0].text.startswith("# ")


async def test_stdio_server_takes_identity_from_configuration():
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "support_agent.mcp_server"],
        env={**os.environ, "SUPPORT_CUSTOMER_EMAIL": "omar@example.com"},
    )
    async with Client(params) as client:
        mine = body(await client.call_tool("list_my_shipments", {}))
    assert [s["tracking_id"] for s in mine["shipments"]] == ["TRK2001"]


def test_unknown_customer_refuses_to_start(monkeypatch, capsys):
    from support_agent import mcp_server

    monkeypatch.setenv("SUPPORT_CUSTOMER_EMAIL", "attacker@example.com")
    assert mcp_server.main() == 2
    assert "never from the model" in capsys.readouterr().err

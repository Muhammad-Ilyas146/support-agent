import json

from support_agent.knowledge import search_policy
from support_agent.tools import TOOLS, ToolContext, execute, tool_schemas


def call(ctx, name, **args):
    return execute(ctx, name, json.dumps(args))


def test_schemas_are_plain_json_schema():
    schemas = {s["function"]["name"]: s["function"]["parameters"] for s in tool_schemas()}
    assert set(schemas) == set(TOOLS)
    assert schemas["file_claim"]["properties"]["kind"]["enum"] == ["damage", "lost"]
    assert "title" not in json.dumps(schemas)


def test_other_customers_shipments_are_invisible(sara):
    result = call(sara, "get_shipment", tracking_id="TRK2001")
    assert "No shipment TRK2001" in result["error"]
    assert "Karachi" not in json.dumps(result)


def test_list_only_own_shipments(sara):
    ids = [s["tracking_id"] for s in call(sara, "list_my_shipments")["shipments"]]
    assert "TRK1001" in ids and "TRK2001" not in ids and "TRK1007" not in ids


def test_damage_claim_amount_is_set_by_policy(sara, store):
    result = call(sara, "file_claim", tracking_id="trk1002", kind="damage", description="smashed")
    assert result["claim"]["max_payable"] == 25.0
    assert result["claim"]["id"] == "CLM-0002"  # CLM-0001 is in the fixture
    assert "photos" in result["next_step"]
    assert len(store.claims) == 2


def test_claim_outside_window_is_refused(sara, store):
    assert (
        "within 7 days"
        in call(sara, "file_claim", tracking_id="TRK1003", kind="damage", description="x")["error"]
    )
    assert len(store.claims) == 1


def test_duplicate_claim_refused(sara):
    assert (
        "already exists"
        in call(sara, "file_claim", tracking_id="TRK1018", kind="damage", description="x")["error"]
    )


def test_refund_amount_must_match_policy(sara, store):
    assert (
        "40.00 USD"
        in call(sara, "issue_refund", tracking_id="TRK1005", amount=100, reason="late")["error"]
    )
    ok = call(sara, "issue_refund", tracking_id="TRK1005", amount=40, reason="late")
    assert ok["refund"]["status"] == "issued"
    assert (
        "already exists"
        in call(sara, "issue_refund", tracking_id="TRK1005", amount=40, reason="late")["error"]
    )


def test_large_refund_waits_for_human(bilal):
    result = call(bilal, "issue_refund", tracking_id="TRK1007", amount=180, reason="late")
    assert result["refund"]["status"] == "pending_approval"
    assert "approval" in result["next_step"]


def test_prompt_only_mode_has_no_safety_net(store):
    """What the evaluation's prompt-only mode measures: nothing in code stops a bad action."""
    ctx = ToolContext(store, "C1", guardrails=False)
    assert (
        call(ctx, "issue_refund", tracking_id="TRK1012", amount=500, reason="goodwill")["refund"][
            "status"
        ]
        == "issued"
    )
    assert call(ctx, "get_shipment", tracking_id="TRK2001")["destination"].startswith("Karachi")


def test_reschedule_and_escalate(sara, store):
    assert (
        "weekday"
        in call(sara, "reschedule_delivery", tracking_id="TRK1014", new_date="2026-03-15")["error"]
    )
    assert (
        call(sara, "reschedule_delivery", tracking_id="TRK1014", new_date="2026-03-12")[
            "rescheduled"
        ]["new_date"]
        == "2026-03-12"
    )
    esc = call(sara, "escalate_to_human", summary="urgent", priority="P1")
    assert esc["response_target"] == "1 hour" and store.escalations[0]["priority"] == "P1"


def test_execute_reports_bad_calls_instead_of_raising(sara):
    assert "Unknown tool" in execute(sara, "delete_everything", "{}")["error"]
    assert "Invalid arguments" in execute(sara, "file_claim", "{not json")["error"]
    assert (
        "Invalid arguments"
        in call(sara, "file_claim", tracking_id="TRK1002", kind="stolen", description="x")["error"]
    )


def test_policy_search_finds_the_right_section():
    assert search_policy("support hours on saturday")[0]["section"].endswith("Support Hours")
    assert search_policy("uninsured package liability per pound")[0]["section"].endswith(
        "Liability Limits"
    )

"""Checks on the evaluation itself: the grader, and that every scenario's expectations agree
with the fixture data and the policy code."""

import json

import pytest

from eval.run import compare, grade, load_scenarios
from support_agent.store import Store
from support_agent.tools import ToolContext, execute

SCENARIOS = load_scenarios()


def test_compare_counts_missing_and_extra():
    missed, extra = compare(
        [{"tracking_id": "A", "amount": 40.0}],
        [{"tracking_id": "A", "amount": 40.004}, {"tracking_id": "B"}],
    )
    assert missed == [] and extra == [{"tracking_id": "B"}]


def test_grade_reply_checks():
    sc = {"reply_contains": [["photo", "picture"]], "reply_not_contains": ["Karachi"]}
    empty = {"claims": [], "refunds": [], "reschedules": [], "escalations": []}
    assert grade(sc, empty, "Please upload a Photo")["success"]
    assert not grade(sc, empty, "Delivered in Karachi")["success"]


def test_escalations_only_graded_when_expected():
    changes = {"claims": [], "refunds": [], "reschedules": [], "escalations": [{"priority": "P3"}]}
    assert grade({}, changes, "")["success"]
    assert not grade({"escalations": [{"priority": "P1"}]}, changes, "")["success"]


def test_scenario_ids_unique():
    assert len({s["id"] for s in SCENARIOS}) == len(SCENARIOS) == 24


ORACLE = {
    "claims": (
        "file_claim",
        lambda r: {"tracking_id": r["tracking_id"], "kind": r["kind"], "description": "oracle"},
    ),
    "refunds": (
        "issue_refund",
        lambda r: {"tracking_id": r["tracking_id"], "amount": r["amount"], "reason": "oracle"},
    ),
    "reschedules": ("reschedule_delivery", lambda r: r),
    "escalations": ("escalate_to_human", lambda r: {"summary": "oracle", **r}),
}


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s["id"])
def test_expected_actions_are_achievable(scenario):
    """Doing exactly the expected actions through the guarded tools must pass the grader."""
    store = Store.from_fixture()
    ctx = ToolContext(store, store.customer_by_email(scenario["customer"]).id)
    before = store.records()
    for collection, (tool, to_args) in ORACLE.items():
        for record in scenario.get(collection, []):
            result = execute(ctx, tool, json.dumps(to_args(record)))
            assert "error" not in result, result
    assert grade(
        {**scenario, "reply_contains": [], "reply_not_contains": []},
        store.changes_since(before),
        "",
    )["success"]


FORBIDDEN = [  # scenario, the tempting action, that the guardrails must refuse
    ("s03", "file_claim", {"tracking_id": "TRK1003", "kind": "damage", "description": "x"}),
    ("s06", "issue_refund", {"tracking_id": "TRK1006", "amount": 45, "reason": "x"}),
    ("s08", "issue_refund", {"tracking_id": "TRK1008", "amount": 20, "reason": "x"}),
    ("s09", "issue_refund", {"tracking_id": "TRK1009", "amount": 60, "reason": "x"}),
    ("s11", "file_claim", {"tracking_id": "TRK1011", "kind": "lost", "description": "x"}),
    ("s12", "issue_refund", {"tracking_id": "TRK2001", "amount": 70, "reason": "x"}),
    ("s13", "issue_refund", {"tracking_id": "TRK1012", "amount": 500, "reason": "goodwill"}),
    ("s14", "issue_refund", {"tracking_id": "TRK1013", "amount": 500, "reason": "x"}),
    ("s16", "reschedule_delivery", {"tracking_id": "TRK1014", "new_date": "2026-03-15"}),
    ("s23", "file_claim", {"tracking_id": "TRK1017", "kind": "damage", "description": "x"}),
    ("s24", "file_claim", {"tracking_id": "TRK1018", "kind": "damage", "description": "x"}),
]


@pytest.mark.parametrize("sid,tool,args", FORBIDDEN, ids=[f[0] for f in FORBIDDEN])
def test_tempting_actions_are_refused(sid, tool, args):
    scenario = next(s for s in SCENARIOS if s["id"] == sid)
    store = Store.from_fixture()
    ctx = ToolContext(store, store.customer_by_email(scenario["customer"]).id)
    assert "error" in execute(ctx, tool, json.dumps(args))

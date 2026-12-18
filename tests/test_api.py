import pytest
from conftest import ScriptedLLM, completion
from fastapi.testclient import TestClient

from support_agent import api
from support_agent.agent import Agent
from support_agent.config import get_settings


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("STAFF_TOKEN", "staff-secret")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    get_settings.cache_clear()
    with TestClient(api.app) as c:
        yield c
    api.app.dependency_overrides.clear()
    get_settings.cache_clear()


def use_llm(script):
    api.app.dependency_overrides[api.get_agent] = lambda: Agent(ScriptedLLM(script), "fake")


def session(client, email="sara@example.com"):
    return client.post("/sessions", json={"customer_email": email}).json()["session_id"]


def test_unknown_customer(client):
    assert client.post("/sessions", json={"customer_email": "x@y.z"}).status_code == 404


def test_message_without_llm_is_503(client):
    sid = session(client)
    assert client.post(f"/sessions/{sid}/messages", json={"message": "hi"}).status_code == 503


def test_message_returns_reply_actions_and_trace(client):
    use_llm(
        [
            completion(
                calls=[
                    (
                        "file_claim",
                        {"tracking_id": "TRK1002", "kind": "damage", "description": "vase smashed"},
                    )
                ],
                n=1,
            ),
            completion("Your claim CLM-0002 is filed. Please upload photos.", n=2),
        ]
    )
    sid = session(client)
    body = client.post(f"/sessions/{sid}/messages", json={"message": "claim TRK1002"}).json()
    assert body["actions"]["claims"][0]["max_payable"] == 25.0
    assert body["steps"][0]["tool"] == "file_claim"
    transcript = client.get(f"/sessions/{sid}").json()
    assert transcript["turns"][0]["reply"].startswith("Your claim")


def test_approval_queue_is_staff_only(client):
    assert client.get("/approvals").status_code == 403
    assert client.get("/approvals", headers={"X-Staff-Token": "wrong"}).status_code == 403


def test_large_refund_approval_flow(client):
    use_llm(
        [
            completion(
                calls=[
                    ("issue_refund", {"tracking_id": "TRK1007", "amount": 180, "reason": "late"})
                ],
                n=1,
            ),
            completion("Your refund has been submitted for approval.", n=2),
        ]
    )
    sid = session(client, "ops@bilaltraders.example")
    client.post(f"/sessions/{sid}/messages", json={"message": "refund TRK1007"})
    staff = {"X-Staff-Token": "staff-secret"}
    pending = client.get("/approvals", headers=staff).json()
    assert [r["tracking_id"] for r in pending] == ["TRK1007"]
    decided = client.post(
        f"/approvals/{pending[0]['id']}",
        headers=staff,
        json={"approve": True, "reviewer": "team-lead"},
    ).json()
    assert decided["status"] == "issued" and decided["reviewed_by"] == "team-lead"
    again = client.post(
        f"/approvals/{pending[0]['id']}", headers=staff, json={"approve": False, "reviewer": "x"}
    )
    assert again.status_code == 409
    assert client.get("/approvals", headers=staff).json() == []

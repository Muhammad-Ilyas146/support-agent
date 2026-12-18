from conftest import ScriptedLLM, completion

from support_agent.agent import FALLBACK, Agent


def test_tool_call_then_answer(sara):
    llm = ScriptedLLM(
        [
            completion(calls=[("get_shipment", {"tracking_id": "TRK1001"})], n=1),
            completion("TRK1001 is in transit and due on 12 March.", n=2),
        ]
    )
    history = []
    turn = Agent(llm, "fake").respond(sara, history, "Where is TRK1001?")
    assert turn.reply.startswith("TRK1001 is in transit")
    assert [s.tool for s in turn.steps] == ["get_shipment"]
    assert turn.steps[0].result["status"] == "in_transit"
    assert turn.prompt_tokens == 200 and turn.completion_tokens == 20
    # user, assistant(tool call), tool result, assistant(answer)
    assert [m["role"] for m in history] == ["user", "assistant", "tool", "assistant"]
    assert history[2]["tool_call_id"] == "call_1_0"


def test_system_prompt_has_customer_and_date(sara):
    llm = ScriptedLLM([completion("Hello", n=1)])
    Agent(llm, "fake").respond(sara, [], "hi")
    system = llm.requests[0]["messages"][0]["content"]
    assert "Sara Khan" in system and "2026-03-10" in system
    assert llm.requests[0]["temperature"] == 0 and len(llm.requests[0]["tools"]) == 7


def test_tool_errors_go_back_to_the_model(sara, store):
    llm = ScriptedLLM(
        [
            completion(
                calls=[
                    (
                        "file_claim",
                        {"tracking_id": "TRK1003", "kind": "damage", "description": "broken"},
                    )
                ],
                n=1,
            ),
            completion("Sorry, claims must be filed within 7 days of delivery.", n=2),
        ]
    )
    turn = Agent(llm, "fake").respond(sara, [], "file a claim for TRK1003")
    assert "within 7 days" in turn.steps[0].result["error"]
    assert "within 7 days" in llm.requests[1]["messages"][-1]["content"]
    assert len(store.claims) == 1  # nothing written


def test_parallel_tool_calls(sara, store):
    llm = ScriptedLLM(
        [
            completion(
                calls=[
                    ("file_claim", {"tracking_id": t, "kind": "damage", "description": "x"})
                    for t in ("TRK1015", "TRK1016")
                ],
                n=1,
            ),
            completion("Both claims are filed.", n=2),
        ]
    )
    turn = Agent(llm, "fake").respond(sara, [], "claims for TRK1015 and TRK1016")
    assert len(turn.steps) == 2 and len(store.claims) == 3


def test_step_limit(sara):
    loop = [completion(calls=[("list_my_shipments", {})], n=i) for i in range(3)]
    turn = Agent(ScriptedLLM(loop), "fake", max_steps=3).respond(sara, [], "hi")
    assert turn.hit_step_limit and turn.reply == FALLBACK

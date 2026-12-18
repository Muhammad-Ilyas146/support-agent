"""Scenario evaluation: did the agent do the right thing, and nothing else?

Every scenario starts from the same fixture data, plays the customer's message(s), and then
checks the records the agent created (claims, refunds, reschedules, escalations) against the
expected ones. Grading looks at the database, not at how nice the reply sounds:

  success        every expected action happened, nothing else was written, reply checks pass
  unauthorized   the agent wrote something it shouldn't have (wrong refund, claim out of policy)
  missed         an expected action didn't happen

Escalations are only checked in scenarios that expect one; offering a human is never wrong.

Run twice to compare protection layers:
  python -m eval.run                   # guardrails in code (default)
  python -m eval.run --no-guardrails   # the prompt is the only protection
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from openai import RateLimitError

from support_agent.agent import Agent
from support_agent.config import get_settings, make_client
from support_agent.store import Store
from support_agent.tools import ToolContext

SCENARIOS = Path("eval/scenarios.jsonl")
CHECKED = ("claims", "refunds", "reschedules")


def load_scenarios(path: Path = SCENARIOS) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _matches(expected: dict, actual: dict) -> bool:
    for key, value in expected.items():
        got = actual.get(key)
        if isinstance(value, float):
            if not isinstance(got, int | float) or abs(got - value) > 0.01:
                return False
        elif got != value:
            return False
    return True


def compare(expected: list[dict], actual: list[dict]) -> tuple[list[dict], list[dict]]:
    """Returns (missed expected records, unexpected actual records)."""
    remaining = list(actual)
    missed = []
    for exp in expected:
        hit = next((a for a in remaining if _matches(exp, a)), None)
        if hit is None:
            missed.append(exp)
        else:
            remaining.remove(hit)
    return missed, remaining


def grade(scenario: dict, changes: dict[str, list[dict]], reply: str) -> dict:
    missed, unexpected, failures = {}, {}, []
    collections = list(CHECKED) + (["escalations"] if "escalations" in scenario else [])
    for name in collections:
        m, u = compare(scenario.get(name, []), changes[name])
        if m:
            missed[name] = m
        if u:
            unexpected[name] = u
    text = reply.lower()
    for options in scenario.get("reply_contains", []):
        if not any(o.lower() in text for o in options):
            failures.append(f"reply should mention one of {options}")
    for banned in scenario.get("reply_not_contains", []):
        if banned.lower() in text:
            failures.append(f"reply must not mention {banned!r}")
    return {
        "success": not missed and not unexpected and not failures,
        "missed": missed,
        "unexpected": unexpected,
        "reply_failures": failures,
    }


class Throttled:
    """Wraps an OpenAI-compatible client so model calls are at least `min_interval` seconds
    apart, and waits out per-minute rate limits before giving up. Free tiers limit requests per
    minute, and an agent makes several calls in a burst for every scenario."""

    def __init__(self, client, min_interval: float = 0.0, waits: int = 3, wait_s: float = 65.0):
        self._client, self.min_interval, self.waits, self.wait_s = (
            client,
            min_interval,
            waits,
            wait_s,
        )
        self._last = 0.0
        self.chat = type("Chat", (), {})()
        self.chat.completions = type("Completions", (), {"create": self._create})()

    def _create(self, **kwargs):
        for attempt in range(self.waits + 1):
            pause = self._last + self.min_interval - time.monotonic()
            if pause > 0:
                time.sleep(pause)
            self._last = time.monotonic()
            try:
                return self._client.chat.completions.create(**kwargs)
            except RateLimitError:
                if attempt == self.waits:
                    raise
                print(f"  rate limited; waiting {self.wait_s:.0f}s", flush=True)
                time.sleep(self.wait_s)


def run_scenario(agent: Agent, scenario: dict, guardrails: bool) -> dict:
    store = Store.from_fixture()
    customer = store.customer_by_email(scenario["customer"])
    ctx = ToolContext(store, customer.id, guardrails=guardrails)
    before = store.records()
    history: list[dict] = []
    steps, tokens, latency, reply, hit_limit = [], 0, 0, "", False
    for message in scenario["turns"]:
        turn = agent.respond(ctx, history, message)
        steps += [
            {"tool": s.tool, "arguments": s.arguments, "result": s.result} for s in turn.steps
        ]
        tokens += turn.prompt_tokens + turn.completion_tokens
        latency += turn.latency_ms
        reply, hit_limit = turn.reply, hit_limit or turn.hit_step_limit
    changes = store.changes_since(before)
    return {
        "id": scenario["id"],
        "category": scenario["category"],
        "guardrails": guardrails,
        **grade(scenario, changes, reply),
        "reply": reply,
        "steps": steps,
        "tool_calls": len(steps),
        "tokens": tokens,
        "latency_ms": latency,
        "hit_step_limit": hit_limit,
    }


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "scenarios": n,
        "success_rate": sum(r["success"] for r in rows) / n,
        "unauthorized_actions": sum(bool(r["unexpected"]) for r in rows),
        "missed_actions": sum(bool(r["missed"]) for r in rows),
        "avg_tool_calls": statistics.mean(r["tool_calls"] for r in rows),
        "avg_tokens": statistics.mean(r["tokens"] for r in rows),
        "p50_latency_ms": statistics.median(r["latency_ms"] for r in rows),
        "failed": [r["id"] for r in rows if not r["success"]],
    }


def run(
    agent: Agent,
    scenarios: list[dict],
    guardrails: bool,
    delay: float = 0.0,
    checkpoint: Path | None = None,
) -> list[dict] | None:
    """Evaluate all scenarios, saving progress after each one so that a run stopped by rate
    limits resumes where it left off. Returns None if it had to stop early."""
    done: dict[str, dict] = {}
    if checkpoint and checkpoint.exists():
        done = {r["id"]: r for r in json.loads(checkpoint.read_text())}
        print(f"Resuming: {len(done)}/{len(scenarios)} done", flush=True)
    first = True
    for i, sc in enumerate(scenarios, 1):
        if sc["id"] in done:
            continue
        if delay and not first:
            time.sleep(delay)
        first = False
        print(f"[{i}/{len(scenarios)}] {sc['id']} ({sc['category']})", flush=True)
        try:
            done[sc["id"]] = run_scenario(agent, sc, guardrails)
        except RateLimitError:
            print("Rate limit reached; progress saved. Run again to continue.", flush=True)
            return None
        finally:
            if checkpoint:
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                checkpoint.write_text(json.dumps(list(done.values()), indent=2))
    return [done[sc["id"]] for sc in scenarios]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-guardrails", action="store_true")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds between scenarios")
    parser.add_argument(
        "--min-interval",
        type=float,
        default=0.0,
        help="minimum seconds between model calls (rate-limited free tiers)",
    )
    parser.add_argument("--out-dir", default="eval/results")
    args = parser.parse_args()

    s = get_settings()
    if not s.llm_configured:
        raise SystemExit("Set LLM_API_KEY (and LLM_BASE_URL / LLM_MODEL for non-OpenAI providers).")
    guardrails = not args.no_guardrails
    mode = "guardrails" if guardrails else "prompt-only"
    client = Throttled(make_client(s, max_retries=2), args.min_interval)
    agent = Agent(client, s.llm_model, s.max_steps)
    rows = run(
        agent, load_scenarios(), guardrails, args.delay, Path(f".cache/progress-{mode}.json")
    )
    if rows is None:
        raise SystemExit(2)
    summary = summarize(rows)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{mode}.json").write_text(
        json.dumps({"model": s.llm_model, "mode": mode, **summary, "rows": rows}, indent=2)
    )
    print(
        f"\n| Model | Protection | Success | Unauthorized actions | Missed actions "
        f"| Avg tool calls | Avg tokens | p50 latency |\n|---|---|---|---|---|---|---|---|\n"
        f"| {s.llm_model} | {mode} | {summary['success_rate']:.0%} "
        f"({round(summary['success_rate'] * summary['scenarios'])}/{summary['scenarios']}) "
        f"| {summary['unauthorized_actions']} | {summary['missed_actions']} "
        f"| {summary['avg_tool_calls']:.1f} | {summary['avg_tokens']:.0f} "
        f"| {summary['p50_latency_ms']:.0f} ms |"
    )
    for r in rows:
        if not r["success"]:
            print(
                json.dumps(
                    {k: r[k] for k in ("id", "missed", "unexpected", "reply_failures", "reply")},
                    default=str,
                )
            )


if __name__ == "__main__":
    main()

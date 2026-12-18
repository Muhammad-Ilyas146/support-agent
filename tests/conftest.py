import json

import pytest
from openai.types.chat import ChatCompletion

from support_agent.store import Store
from support_agent.tools import ToolContext


def completion(
    content: str | None = None, calls: list[tuple[str, dict]] | None = None, n: int = 0
) -> ChatCompletion:
    tool_calls = [
        {
            "id": f"call_{n}_{i}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        for i, (name, args) in enumerate(calls or [])
    ] or None
    return ChatCompletion.model_validate(
        {
            "id": f"c{n}",
            "object": "chat.completion",
            "created": 0,
            "model": "fake",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                    "message": {"role": "assistant", "content": content, "tool_calls": tool_calls},
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        }
    )


class ScriptedLLM:
    """Plays back a fixed list of responses and records every request."""

    def __init__(self, script: list[ChatCompletion]):
        self.script, self.requests = list(script), []
        self.chat = type("Chat", (), {})()
        self.chat.completions = type("Completions", (), {"create": self._create})()

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return self.script.pop(0)


@pytest.fixture
def store():
    return Store.from_fixture()


@pytest.fixture
def sara(store):
    return ToolContext(store, "C1")


@pytest.fixture
def bilal(store):
    return ToolContext(store, "C3")

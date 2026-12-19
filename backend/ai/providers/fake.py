"""
Deterministic, scripted provider for tests. It sends nothing anywhere.

Usage:
    fake = FakeProvider()
    fake.queue('{"questions": [...]}')           # next reply
    fake.queue_error(ProviderTimeoutError())       # or the next failure
    ... run the task ...
    fake.requests                                  # exactly what was "sent"

An empty script is a test bug, so it fails loudly instead of inventing output.
"""

from collections import deque

from backend.ai.types import AIRequest, AIResponse, Usage


class FakeProvider:
    name = "fake"

    def __init__(self):
        self._script: deque = deque()
        self.requests: list[AIRequest] = []

    def queue(self, text: str, *, usage: Usage | None = None,
              finish_reason: str = "stop", tool_calls: bool = False) -> None:
        self._script.append(("reply", text, usage or Usage(10, 20), finish_reason, tool_calls))

    def queue_error(self, error: Exception) -> None:
        self._script.append(("error", error, None, None, None))

    @property
    def pending(self) -> int:
        return len(self._script)

    def generate(self, request: AIRequest) -> AIResponse:
        self.requests.append(request)
        if not self._script:
            raise AssertionError("FakeProvider has no scripted response left")
        kind, value, usage, finish_reason, tool_calls = self._script.popleft()
        if kind == "error":
            raise value
        return AIResponse(text=value, model=request.model, usage=usage,
                          finish_reason=finish_reason, tool_calls=tool_calls)

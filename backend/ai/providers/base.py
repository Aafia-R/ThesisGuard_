from typing import Protocol

from backend.ai.types import AIRequest, AIResponse


class AIProvider(Protocol):
    """
    The only thing the rest of ThesisGuard knows about a provider.

    An adapter turns an AIRequest into the provider's own API call and the
    reply back into an AIResponse, raising the Provider* errors from
    backend.ai.errors on failure. It must never add tools, extra context or
    other messages, and must never log request or response content.
    """

    name: str

    def generate(self, request: AIRequest) -> AIResponse: ...

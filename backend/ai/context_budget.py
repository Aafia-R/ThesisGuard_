"""
Context-window guard (CP9): never send a prompt the model cannot hold, and
never accept a response to a prompt that may have been cut.

Why both checks:
  * Ollama's OpenAI endpoint cannot set the context per request (server
    setting), and its documentation does not say what happens to a prompt
    that is longer than the context. A cut prompt may lose the system
    instructions or the DATA-block markers, which are safety-relevant.
  * The token count a provider REPORTS after the call describes the prompt
    it actually processed, possibly already truncated, so it cannot be the
    primary safeguard. It is the second check.

1. PRE-REQUEST (primary; before the usage reservation and before ANY
   provider request, for the initial request AND every repair request):

       estimate = sum over messages of ceil(utf8_bytes / BYTES_PER_TOKEN_FLOOR)
                  + PER_MESSAGE_OVERHEAD_TOKENS        (chat-template role markers)
                  + REQUEST_OVERHEAD_TOKENS
       limit    = floor(context window * CONTEXT_SAFETY_MARGIN) - max output tokens
       refuse if estimate > limit   (also against a documented per-request limit)

   BYTES_PER_TOKEN_FLOOR = 3 is a conservative DOCUMENTED ESTIMATE, not a
   proof: the only provable bound for byte-level tokenizers is one token
   per byte, which would leave almost no room. English text in the BPE
   tokenizers of current models typically averages about 4 or more bytes
   per token, and counting BYTES (not characters) makes accented or other
   non-ASCII text more conservative still. No model-specific tokenizer is
   installed (none is available offline for every model, and adding one
   would be a new dependency).

2. POST-RESPONSE (second check; real destinations that report usage):
     * reported input + max output > context window  -> overflow suspected;
     * reported input > estimate                     -> the estimate was not
       conservative for this model, so the pre-request guarantee does not
       hold (a prompt cut because the estimate was too low also shows up
       here: the server keeps more tokens than were estimated).
   Each raises AIContextOverflowSuspectedError: the response is not used.

   What NO response-side check can detect: a catalog context window LARGER
   than the server's real one (e.g. the catalog says 8192, the server runs
   the 4096 default). The server then cuts the prompt to its own limit and
   reports a count between the real size and our estimate. The catalog
   value must therefore equal the server setting; CP9 Phase 2 verifies it
   against the running server before any evaluation call.

CP9 Phase 2 measures the real bytes-per-token of each evaluated model from
the reported counts; the evaluation fails if any observation is below the
floor (backend/evaluation/plan.py).
"""

import math
from dataclasses import dataclass

CONTEXT_SAFETY_MARGIN = 0.9
BYTES_PER_TOKEN_FLOOR = 3.0
PER_MESSAGE_OVERHEAD_TOKENS = 8
REQUEST_OVERHEAD_TOKENS = 16


def estimate_input_tokens(messages) -> int:
    """Conservative token estimate of the prompt (see module docstring)."""
    return REQUEST_OVERHEAD_TOKENS + sum(
        math.ceil(len(message.content.encode("utf-8")) / BYTES_PER_TOKEN_FLOOR) + PER_MESSAGE_OVERHEAD_TOKENS
        for message in messages)


def input_limit(model, max_output_tokens: int) -> int:
    """Prompt tokens allowed: the safe part of the window minus the output, and any per-request limit."""
    limit = int(model.context_window_tokens * CONTEXT_SAFETY_MARGIN) - max_output_tokens
    if model.max_request_tokens:
        limit = min(limit, model.max_request_tokens - max_output_tokens)
    return limit


@dataclass(frozen=True)
class ContextFit:
    estimated_tokens: int
    limit_tokens: int

    @property
    def fits(self) -> bool:
        return self.estimated_tokens <= self.limit_tokens


def fit(messages, model, max_output_tokens: int) -> ContextFit:
    return ContextFit(estimate_input_tokens(messages), input_limit(model, max_output_tokens))


def reported_context_problem(reported_input_tokens: int | None, estimated_tokens: int, model,
                             max_output_tokens: int) -> str | None:
    """The post-response check: None if plausible, else a short reason code."""
    if reported_input_tokens is None or not model.reports_usage:
        return None
    if reported_input_tokens + max_output_tokens > model.context_window_tokens:
        return "reported_prompt_fills_the_window"
    if reported_input_tokens > estimated_tokens:
        return "reported_prompt_exceeds_the_estimate"
    return None

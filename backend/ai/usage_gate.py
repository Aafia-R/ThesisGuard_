"""
The usage gate: the last step before, and the first step after, every
provider attempt.

    authorize_attempt()   the AUTHORISATION BOUNDARY of one attempt. In
                          production (DatabaseUsageGate) this is transaction
                          T1: the final policy + consent check, the daily-
                          limit reservation and the call record, all in one
                          BEGIN IMMEDIATE transaction committed immediately
                          before sending. If it raises, nothing is sent.
    complete_attempt()    records the outcome exactly once and corrects the
                          reservation to what was actually charged.

AIService depends only on this interface, so the AI pipeline does not know
about database tables. Implementations:
  * DatabaseUsageGate   (backend/modules/ai_governance/usage.py) production
  * EphemeralUsageGate  (below) for the mock self-check and DB-free unit
                        tests: the same final policy check, but no records
                        and no persistent limits.
"""

import math
from dataclasses import dataclass
from typing import Protocol

from backend.ai import errors
from backend.policy.engine import Decision, PolicyEngine
from backend.shared.ai_catalog import Destination, ModelSpec
from backend.shared.data_classification import DataClass


@dataclass(frozen=True)
class AttemptContext:
    request_id: str
    attempt_no: int
    attempt_kind: str            # initial | retry | repair
    user_id: int
    task: str
    task_version: int
    purpose: str
    data_class: DataClass
    model: ModelSpec
    destination: Destination
    reserved_input_tokens: int
    reserved_output_tokens: int
    fields_sent: dict            # field names and counts only (never content)


@dataclass(frozen=True)
class Reservation:
    record_id: int | None        # None for the ephemeral gate
    decision: Decision           # the decision that authorised THIS attempt
    reserved_input_tokens: int
    reserved_output_tokens: int


def reservation_estimate(messages, max_output_tokens: int) -> tuple[int, int]:
    """
    Tokens reserved against daily limits before sending:
        input  = ceil(characters / 3.0) + 8 per message   (conservative)
        output = the request's FULL output allowance (the model may use all
                 of it, including reasoning tokens)
    """
    characters = sum(len(message.content) for message in messages)
    return math.ceil(characters / 3.0) + 8 * len(messages), max_output_tokens


def compute_charge(*, transmitted: str, documented_rejection: bool, reserved_input: int,
                   reserved_output: int, input_tokens: int | None,
                   output_tokens: int | None) -> tuple[int, int]:
    """
    (requests, tokens) to charge for one finished attempt.
      never sent, or a documented rejection          -> 0, 0     (full refund)
      ambiguous ("assumed")                          -> 1, the full reservation
      sent: provider-reported usage where reported,  -> 1, actual input/output,
            the reservation for anything not reported      may EXCEED the reservation
    """
    if transmitted == "no" or (transmitted == "yes" and documented_rejection):
        return 0, 0
    if transmitted == "assumed":
        return 1, reserved_input + reserved_output
    used_input = input_tokens if input_tokens is not None else reserved_input
    used_output = output_tokens if output_tokens is not None else reserved_output
    return 1, max(0, used_input) + max(0, used_output)


def raise_for_decision(decision: Decision) -> None:
    if decision.outcome == "deny":
        raise errors.DataPolicyDeniedError(decision.reason)
    if decision.outcome == "consent_required":
        raise errors.DataPolicyConsentRequiredError(decision.reason)


class UsageGate(Protocol):
    def authorize_attempt(self, context: AttemptContext) -> Reservation: ...

    def complete_attempt(self, reservation: Reservation, context: AttemptContext, *,
                         transmitted: str, outcome: str, documented_rejection: bool,
                         input_tokens: int | None, output_tokens: int | None,
                         duration_ms: int) -> bool: ...


class EphemeralUsageGate:
    """
    Final policy check only; nothing is recorded and no daily limits apply.
    For the mock-only self-check and unit tests without a database. The
    production service is always built with DatabaseUsageGate.
    """

    def __init__(self, policy: PolicyEngine):
        self.policy = policy

    def authorize_attempt(self, context: AttemptContext) -> Reservation:
        decision = self.policy.authorize(
            destination=context.destination.key, data_class=context.data_class,
            purpose=context.purpose, user_id=context.user_id,
        )
        raise_for_decision(decision)
        return Reservation(None, decision, context.reserved_input_tokens, context.reserved_output_tokens)

    def complete_attempt(self, reservation, context, **outcome) -> bool:
        return True

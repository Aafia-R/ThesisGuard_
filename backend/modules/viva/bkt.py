"""
Bayesian Knowledge Tracing with three observable outcomes (CP11). Pure.

Hidden state per aspect: K (the student can defend this aspect) or not-K.
P(K) is the "mastery" estimate.

Observation model (one evaluated answer -> strong / partial / weak):
                 strong                      partial            weak
    given K      1 - slip - partial_known    partial_known      slip
    given not-K  guess                       partial_unknown    1 - guess - partial_unknown

Update after observing outcome o (Bayes' rule, then learning):
    P(K | o) = P(o | K) P(K) / P(o),   P(o) = P(o | K) P(K) + P(o | not-K) (1 - P(K))
    P(K)'    = P(K | o) + (1 - P(K | o)) * learn         (no forgetting)

Prediction of the next outcome (used by Expectimax as chance probabilities):
    P(o) = P(K) P(o | K) + (1 - P(K)) P(o | not-K)

THE PARAMETERS ARE ASSUMPTIONS, NOT CALIBRATED VALUES. They were chosen to
be plausible and to satisfy the identifiability conditions below; they have
not been fitted to any data. They are versioned and stored with each viva
session so its numbers can always be reproduced. README section 7H explains
how calibration would be done.
"""

from dataclasses import asdict, dataclass

BKT_VERSION = 1
OUTCOMES = ("strong", "partial", "weak")


@dataclass(frozen=True)
class BKTParams:
    p_init: float = 0.30          # P(K) before any answer on the aspect
    learn: float = 0.10           # P(not-K -> K) after each answered question
    slip: float = 0.10            # P(weak | K)
    guess: float = 0.15           # P(strong | not-K)
    partial_known: float = 0.25   # P(partial | K)
    partial_unknown: float = 0.30 # P(partial | not-K)

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a probability")
        if self.slip + self.partial_known > 1 or self.guess + self.partial_unknown > 1:
            raise ValueError("emission probabilities must sum to 1")
        # Identifiability: a strong answer must be more likely with K, a weak one less likely.
        if not self.emission("strong", True) > self.emission("strong", False):
            raise ValueError("P(strong | K) must exceed P(strong | not-K)")
        if not self.emission("weak", True) < self.emission("weak", False):
            raise ValueError("P(weak | K) must be below P(weak | not-K)")

    def emission(self, outcome: str, known: bool) -> float:
        if known:
            return {"strong": 1 - self.slip - self.partial_known, "partial": self.partial_known,
                    "weak": self.slip}[outcome]
        return {"strong": self.guess, "partial": self.partial_unknown,
                "weak": 1 - self.guess - self.partial_unknown}[outcome]

    def as_dict(self) -> dict:
        return {"version": BKT_VERSION, **asdict(self)}


def predict(p_known: float, params: BKTParams) -> dict[str, float]:
    """P(next outcome) for each outcome; sums to 1."""
    return {o: p_known * params.emission(o, True) + (1 - p_known) * params.emission(o, False) for o in OUTCOMES}


def posterior(p_known: float, outcome: str, params: BKTParams) -> float:
    """P(K | outcome), before learning."""
    likelihood_known = params.emission(outcome, True) * p_known
    total = likelihood_known + params.emission(outcome, False) * (1 - p_known)
    return likelihood_known / total if total > 0 else p_known


def update(p_known: float, outcome: str, params: BKTParams, *, learn: bool = True) -> float:
    """
    P(K) after observing `outcome` and the learning transition. `learn=False` skips the
    transition: a non-answer ("I don't know") is evidence, but no practice took place.
    """
    conditioned = posterior(p_known, outcome, params)
    return conditioned + (1 - conditioned) * params.learn if learn else conditioned

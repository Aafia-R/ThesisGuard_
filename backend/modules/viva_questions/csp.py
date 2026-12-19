"""
CSP question selection (CP10b; README section 7F). Pure: no database, no AI.

Formulation (CSP_VERSION 2)
  variables   x_c in {0, 1} for every candidate c (selected or not)
  domains     x_c is fixed to 0 unless c is VALID NOW (grounded, every
              thesis quote re-checked against the current text, every cited
              work present, verified, not retracted, unchanged)
  hard        H1  <= max_per_aspect per aspect, <= max_total in total
  (never      H2  a candidate is selected at most once (it is one Boolean)
   relaxed)   H3  duplicates are mutually exclusive (word Jaccard >= threshold,
                  or the same main thesis span and the same category)
              H4  evidence validity = the domain filter above
  balance     B1  every aspect with a valid candidate is covered
  (hard when  B2  every examiner with a valid candidate is covered, and no
   feasible,      examiner has more than ceil(k/2) questions, k = ACTUAL size
   relaxed        of the selected set
   B3, B2,    B3  at most floor(k/2) 'justify' questions, and every covered
   B1 in          aspect with a valid probe/challenge candidate gets one
   order)
  objective   for a fixed size k, lexicographic: evidence strength (located
              thesis quotes, max 3, + 1 for a verified literature reference),
              then difficulty (challenge 2, probe 1, justify 0), then the
              lexicographically smallest set of candidate keys (tie-break).
  search      balance levels strictest first; within a level, k from the
              largest possible size down; for each k ONE branch-and-bound
              search over combinations (value order) maximising (value, tie)
              lexicographically. tie = sum of 2^(n-1-i), i = the candidate's
              index in key order: for equal-size sets the larger tie IS the
              lexicographically smaller key tuple, so the tie-break is part
              of the objective and branches that can only tie are cut.
              The first (level, k) with a solution wins: a smaller balanced
              set is preferred to a larger unbalanced one.
  bound       the smallest of three valid relaxations: per aspect (exact
              best non-duplicate picks within each aspect, combined by a
              dynamic program), per examiner cap, per 'justify' cap.
  look-ahead  sound counting checks on the remaining compatible candidates:
              slots fillable under the per-aspect cap, the examiner cap and
              the 'justify' cap; every uncovered aspect / examiner still
              coverable; every covered aspect still able to get its probe or
              challenge (B3); and the number of such obligations <= slots.
  budget      a deterministic node budget (CSPConfig.node_budget). If it is
              reached, the result says so (objective['status']): a set found
              so far is returned only if it passed every check, labelled
              "not proven optimal"; otherwise nothing is selected. A
              constraint is never skipped to save time.
  versions    1: the first solver; 2: the same documented winner, faster
              search, node budget.

Deterministic, dependency-free; tests compare it with exhaustive brute force.
"""

import math
import re
from dataclasses import asdict, dataclass, field

CSP_VERSION = 2
NODE_BUDGET = 200_000
BALANCE = ("B1", "B2", "B3")
DIFFICULTY_SCORE = {"justify": 0, "probe": 1, "challenge": 2}
_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class CSPConfig:
    max_total: int = 16
    max_per_aspect: int = 4
    max_candidates_per_aspect: int = 6
    duplicate_jaccard: float = 0.6
    relaxation_order: tuple[str, ...] = ("B3", "B2", "B1")
    node_budget: int = NODE_BUDGET   # deterministic cap on search nodes per selection

    def as_dict(self) -> dict:
        return {"version": CSP_VERSION, **asdict(self), "relaxation_order": list(self.relaxation_order)}


@dataclass(frozen=True)
class Candidate:
    key: str                         # stable identifier (tie-break)
    aspect: str
    category: str
    difficulty: str
    examiner: str
    text: str
    primary_span: tuple | None       # (page, start, end) of the first thesis quote
    thesis_quotes: int               # located thesis quotes
    verified_literature: bool        # cites at least one verified, non-retracted work
    valid: bool                      # H4: valid NOW (see module docstring)

    @property
    def value(self) -> int:
        """Lexicographic score as one integer: evidence first (x100), then difficulty."""
        evidence = min(3, self.thesis_quotes) + (1 if self.verified_literature else 0)
        return 100 * evidence + DIFFICULTY_SCORE[self.difficulty]


@dataclass
class Selection:
    keys: list[str]                              # in presentation order
    size: int
    relaxed: list[str]                           # balance constraints that had to be relaxed
    notices: list[str] = field(default_factory=list)
    objective: dict = field(default_factory=dict)


def words(text: str) -> set[str]:
    return set(_WORD.findall((text or "").lower()))


def duplicates(a: Candidate, b: Candidate, threshold: float) -> bool:
    x, y = words(a.text), words(b.text)
    jaccard = len(x & y) / len(x | y) if x | y else 0.0
    same_evidence = a.primary_span is not None and a.primary_span == b.primary_span and a.category == b.category
    return jaccard >= threshold or same_evidence


def satisfies(chosen: list[Candidate], valid: list[Candidate], active: set[str], config: CSPConfig,
              conflicts: set[frozenset]) -> bool:
    """Every constraint for a COMPLETE selection (also used by the brute-force tests)."""
    k = len(chosen)
    if k == 0 or k > config.max_total or len({c.key for c in chosen}) != k:
        return False
    if any(not c.valid for c in chosen):
        return False
    per_aspect: dict[str, int] = {}
    for c in chosen:
        per_aspect[c.aspect] = per_aspect.get(c.aspect, 0) + 1
    if any(n > config.max_per_aspect for n in per_aspect.values()):
        return False
    keys = [c.key for c in chosen]
    if any(frozenset((a, b)) in conflicts for i, a in enumerate(keys) for b in keys[i + 1:]):
        return False
    if "B1" in active and {c.aspect for c in valid} - set(per_aspect):
        return False
    if "B2" in active:
        per_examiner: dict[str, int] = {}
        for c in chosen:
            per_examiner[c.examiner] = per_examiner.get(c.examiner, 0) + 1
        if {c.examiner for c in valid} - set(per_examiner) or any(n > math.ceil(k / 2)
                                                                    for n in per_examiner.values()):
            return False
    if "B3" in active:
        if sum(1 for c in chosen if c.difficulty == "justify") > k // 2:
            return False
        for aspect in per_aspect:
            hard_available = any(c.aspect == aspect and c.difficulty != "justify" for c in valid)
            if hard_available and not any(c.aspect == aspect and c.difficulty != "justify" for c in chosen):
                return False
    return True


class BudgetExceeded(Exception):
    """The deterministic node budget ran out (see CSPConfig.node_budget)."""


class _Budget:
    def __init__(self, limit: int):
        self.limit, self.used = limit, 0

    def tick(self) -> None:
        self.used += 1
        if self.used > self.limit:
            raise BudgetExceeded()


class _Search:
    """
    The best set of EXACTLY k candidates at one balance level.

    Objective, compared lexicographically: (value, tie), where
    tie = sum of 2^(n-1-i) over the chosen candidates and i is a candidate's
    index in ascending KEY order. For sets of equal size, the larger tie is
    exactly the lexicographically smaller sorted key tuple (the smallest
    index where two sets differ decides, and its weight exceeds all later
    weights together), so this IS the documented tie-break, with no second
    search.

    Combinations are explored in value order (each node chooses the next
    included candidate). A branch is cut when the look-ahead proves no
    completion can satisfy the constraints, or when its upper bound on
    (value, tie) cannot beat the best set found so far. Only complete sets
    that pass `satisfies` are ever accepted.
    """

    def __init__(self, valid, k, active, config, conflicts, budget, order, weight, bound_cache):
        self.valid, self.k, self.active, self.config = valid, k, active, config
        self.conflicts, self.budget, self.order, self.weight = conflicts, budget, order, weight
        self.bound_cache = bound_cache
        self.position = {c.key: i for i, c in enumerate(order)}
        self.examiner_cap = math.ceil(k / 2) if "B2" in active else k
        self.justify_cap = k // 2 if "B3" in active else k
        self.need_aspects = {c.aspect for c in valid} if "B1" in active else set()
        self.need_examiners = {c.examiner for c in valid} if "B2" in active else set()
        self.hard_aspects = {c.aspect for c in valid if c.difficulty != "justify"} if "B3" in active else set()
        self.chosen: list[Candidate] = []
        self.count_aspect: dict[str, int] = {}
        self.count_examiner: dict[str, int] = {}
        self.justify = 0
        self.best = None                                   # (value, tie, [candidates])

    def compatible(self, c: Candidate) -> bool:
        return (self.count_aspect.get(c.aspect, 0) < self.config.max_per_aspect
                and self.count_examiner.get(c.examiner, 0) < self.examiner_cap
                and not (c.difficulty == "justify" and self.justify >= self.justify_cap)
                and not any(frozenset((c.key, x.key)) in self.conflicts for x in self.chosen))

    def feasible(self, rest: list[Candidate], slots: int) -> bool:
        """Sound look-ahead: False only if NO completion from `rest` can satisfy the constraints."""
        if len(rest) < slots:
            return False
        by_aspect: dict[str, int] = {}
        by_examiner: dict[str, int] = {}
        justify = hard_rest = 0
        hard_by_aspect: set[str] = set()
        for c in rest:
            by_aspect[c.aspect] = by_aspect.get(c.aspect, 0) + 1
            by_examiner[c.examiner] = by_examiner.get(c.examiner, 0) + 1
            if c.difficulty == "justify":
                justify += 1
            else:
                hard_rest += 1
                hard_by_aspect.add(c.aspect)
        cap_a = self.config.max_per_aspect
        if sum(min(cap_a - self.count_aspect.get(a, 0), n) for a, n in by_aspect.items()) < slots:
            return False
        if sum(min(self.examiner_cap - self.count_examiner.get(e, 0), n) for e, n in by_examiner.items()) < slots:
            return False
        if hard_rest + min(self.justify_cap - self.justify, justify) < slots:
            return False
        missing_aspects = self.need_aspects - set(self.count_aspect)
        if any(a not in by_aspect for a in missing_aspects):
            return False
        missing_examiners = self.need_examiners - set(self.count_examiner)
        if len(missing_examiners) > slots or any(e not in by_examiner for e in missing_examiners):
            return False
        hard_missing = {a for a in set(self.count_aspect) & self.hard_aspects
                        if not any(x.aspect == a and x.difficulty != "justify" for x in self.chosen)}
        if any(a not in hard_by_aspect for a in hard_missing):
            return False
        return len(missing_aspects) + len(hard_missing) <= slots

    def _aspect_best(self, members: tuple[Candidate, ...], capacity: int) -> list[int]:
        """best[t] = the highest value of t mutually non-duplicate candidates of ONE aspect (t <= capacity)."""
        key = (tuple(c.key for c in members), capacity)
        cached = self.bound_cache.get(key)
        if cached is None:
            cached = [0] + [-1] * capacity
            n = len(members)
            for mask in range(1, 1 << n):
                picked = [members[i] for i in range(n) if mask >> i & 1]
                if len(picked) > capacity:
                    continue
                if any(frozenset((a.key, b.key)) in self.conflicts for i, a in enumerate(picked)
                       for b in picked[i + 1:]):
                    continue
                total = sum(c.value for c in picked)
                if total > cached[len(picked)]:
                    cached[len(picked)] = total
            self.bound_cache[key] = cached
        return cached

    def upper(self, rest: list[Candidate], slots: int) -> int:
        """
        An upper bound on the value of the remaining slots: the smallest of
        three relaxations, each a valid bound on its own:
          * per aspect: within each aspect the exact best non-duplicate picks
            under its remaining capacity, combined across aspects by a small
            dynamic program (duplicates ACROSS aspects are ignored);
          * per examiner capacity, best values only;
          * the 'justify' capacity, best values only.
        """
        per_aspect: dict[str, list[Candidate]] = {}
        per_examiner: dict[str, list[int]] = {}
        per_difficulty: dict[bool, list[int]] = {}
        for c in rest:
            per_aspect.setdefault(c.aspect, []).append(c)
            per_examiner.setdefault(c.examiner, []).append(c.value)
            per_difficulty.setdefault(c.difficulty == "justify", []).append(c.value)

        # dynamic program over aspects: table[s] = best value using exactly s slots
        table = [0] + [-1] * slots
        for aspect in sorted(per_aspect):
            capacity = min(slots, self.config.max_per_aspect - self.count_aspect.get(aspect, 0))
            best = self._aspect_best(tuple(sorted(per_aspect[aspect], key=lambda c: c.key)), capacity)
            nxt = list(table)
            for used, total in enumerate(table):
                if total < 0:
                    continue
                for t in range(1, len(best)):
                    if best[t] >= 0 and used + t <= slots and total + best[t] > nxt[used + t]:
                        nxt[used + t] = total + best[t]
            table = nxt
        by_aspect = table[slots]
        if by_aspect < 0:
            return -1                                       # the slots cannot be filled at all

        def capped(groups: dict, capacity) -> int:
            pool = []
            for group, values in groups.items():
                pool += sorted(values, reverse=True)[:max(0, capacity(group))]
            return sum(sorted(pool, reverse=True)[:slots])

        return min(
            by_aspect,
            capped(per_examiner, lambda e: self.examiner_cap - self.count_examiner.get(e, 0)),
            capped(per_difficulty, lambda is_justify: self.justify_cap - self.justify if is_justify else slots),
        )

    def cannot_win(self, value: int, tie: int, rest: list[Candidate], slots: int) -> bool:
        if self.best is None:
            return False
        upper = self.upper(rest, slots)
        if upper < 0:
            return True
        bound = value + upper
        if bound != self.best[0]:
            return bound < self.best[0]
        best_tie = self.tie_bound(rest, slots, self.best[0] - value)
        return best_tie is None or tie + best_tie <= self.best[1]

    def tie_bound(self, rest: list[Candidate], slots: int, need: int) -> int | None:
        """
        The largest tie any completion can have while still reaching `need`
        more value with exactly `slots` candidates from `rest`, keeping ONLY
        those two requirements (a relaxation, so a valid bound). Greedy in
        key order is exact for that relaxation: take a candidate if the
        remaining slots can still reach the needed value with later ones.
        None: not even the relaxation can reach `need`.
        """
        items = sorted(rest, key=lambda c: c.key)
        total = 0
        for index, candidate in enumerate(items):
            if slots == 0:
                break
            later = sorted((c.value for c in items[index + 1:]), reverse=True)[:slots - 1]
            if candidate.value + sum(later) >= need:
                total += self.weight[candidate.key]
                need -= candidate.value
                slots -= 1
        return total if slots == 0 and need <= 0 else None

    def run(self):
        self.visit(0, 0, 0)
        return self.best

    def visit(self, start: int, value: int, tie: int) -> None:
        self.budget.tick()
        slots = self.k - len(self.chosen)
        if slots == 0:
            if satisfies(self.chosen, self.valid, self.active, self.config, self.conflicts) and \
                    (self.best is None or (value, tie) > (self.best[0], self.best[1])):
                self.best = (value, tie, list(self.chosen))
            return
        rest = [c for c in self.order[start:] if self.compatible(c)]
        if not self.feasible(rest, slots) or self.cannot_win(value, tie, rest, slots):
            return
        for index, candidate in enumerate(rest):
            if len(rest) - index < slots:
                break
            if index and self.cannot_win(value, tie, rest[index:], slots):
                return                                      # later siblings only use candidates from here on
            self.chosen.append(candidate)
            self.count_aspect[candidate.aspect] = self.count_aspect.get(candidate.aspect, 0) + 1
            self.count_examiner[candidate.examiner] = self.count_examiner.get(candidate.examiner, 0) + 1
            self.justify += candidate.difficulty == "justify"
            try:
                self.visit(self.position[candidate.key] + 1, value + candidate.value, tie + self.weight[candidate.key])
            finally:
                self.chosen.pop()
                self.count_aspect[candidate.aspect] -= 1
                if not self.count_aspect[candidate.aspect]:
                    del self.count_aspect[candidate.aspect]
                self.count_examiner[candidate.examiner] -= 1
                if not self.count_examiner[candidate.examiner]:
                    del self.count_examiner[candidate.examiner]
                self.justify -= candidate.difficulty == "justify"


def conflict_pairs(valid: list[Candidate], config: CSPConfig) -> set[frozenset]:
    return {frozenset((a.key, b.key)) for i, a in enumerate(valid) for b in valid[i + 1:]
            if duplicates(a, b, config.duplicate_jaccard)}


BUDGET_NOTICE = ("The selection search reached its node budget ({budget}): the selected set satisfies every hard "
                 "constraint and every balance constraint not listed as relaxed, but it is not proven optimal.")
EXHAUSTED_NOTICE = ("The selection search reached its node budget ({budget}) before it could find or rule out a "
                    "valid set: nothing was selected. The stored candidates are kept; no AI call is repeated.")


def solve(candidates: list[Candidate], config: CSPConfig = CSPConfig(), aspect_order: tuple[str, ...] = ()) -> Selection:
    """
    The documented winner: the strictest balance level that has a solution,
    then the largest size at that level, then the highest value, then the
    lexicographically smallest key tuple. `objective['status']`:
      optimal             proven (the normal case)
      budget_reached      level and size proven; value and tie-break not
                          proven (the set is still fully constraint-checked)
      budget_exhausted    no set found within the budget: empty selection
      no_valid_candidate / infeasible
    """
    valid = sorted((c for c in candidates if c.valid), key=lambda c: c.key)
    base = {"csp": config.as_dict()}
    if not valid:
        return Selection([], 0, [], ["No valid candidate question: nothing could be selected."],
                         {**base, "status": "no_valid_candidate", "nodes": 0})
    conflicts = conflict_pairs(valid, config)
    per_aspect_available: dict[str, int] = {}
    for c in valid:
        per_aspect_available[c.aspect] = per_aspect_available.get(c.aspect, 0) + 1
    largest = min(config.max_total, sum(min(config.max_per_aspect, n) for n in per_aspect_available.values()))
    weight = {c.key: 1 << (len(valid) - 1 - i) for i, c in enumerate(valid)}
    by_value = sorted(valid, key=lambda c: (-c.value, c.key))
    budget = _Budget(config.node_budget)
    bound_cache: dict = {}

    def result(chosen, k, relaxed, value, status, extra_notices=()):
        rank = {aspect: i for i, aspect in enumerate(aspect_order)}
        chosen = sorted(chosen, key=lambda c: (rank.get(c.aspect, len(rank)), c.aspect,
                                               DIFFICULTY_SCORE[c.difficulty], c.key))
        return Selection([c.key for c in chosen], k, relaxed, [*_notices(chosen, valid, relaxed), *extra_notices],
                         {**base, "value": value, "size": k, "largest_possible": largest, "status": status,
                          "nodes": budget.used})

    for level in range(len(config.relaxation_order) + 1):
        relaxed = list(config.relaxation_order[:level])
        active = set(BALANCE) - set(relaxed)
        for k in range(largest, 0, -1):
            search = _Search(valid, k, active, config, conflicts, budget, by_value, weight, bound_cache)
            try:
                found = search.run()
            except BudgetExceeded:
                if search.best is None:
                    return Selection([], 0, relaxed, [EXHAUSTED_NOTICE.format(budget=config.node_budget)],
                                     {**base, "status": "budget_exhausted", "nodes": budget.used,
                                      "stopped_at": {"relaxed": relaxed, "size": k}})
                return result(search.best[2], k, relaxed, search.best[0], "budget_reached",
                              [BUDGET_NOTICE.format(budget=config.node_budget)])
            if found is not None:
                return result(found[2], k, relaxed, found[0], "optimal")
    return Selection([], 0, list(config.relaxation_order), ["No selection satisfies the hard constraints."],
                     {**base, "status": "infeasible", "nodes": budget.used})


RELAXATION_TEXT = {
    "B3": "difficulty balance (at most half 'justify'; a probe/challenge per covered aspect) could not be met",
    "B2": "examiner balance (every perspective covered, none above half of the set) could not be met",
    "B1": "aspect coverage (one question for every aspect with a valid candidate) could not be met",
}


def _notices(chosen: list[Candidate], valid: list[Candidate], relaxed: list[str]) -> list[str]:
    notices = [f"Relaxed {name}: {RELAXATION_TEXT[name]}." for name in relaxed]
    for aspect in sorted({c.aspect for c in valid} - {c.aspect for c in chosen}):
        notices.append(f"Aspect '{aspect}': no question selected (constraints).")
    return notices

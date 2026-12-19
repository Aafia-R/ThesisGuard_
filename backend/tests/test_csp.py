"""
CP10b CSP selector (pure). The solver is compared with EXHAUSTIVE brute force
on many seeded random candidate pools: same choice of balance level, same
set size, same optimum and same tie-break, and every hard constraint holds.
"""

import itertools
import math
import random

import pytest

from backend.modules.viva_questions.csp import (
    BALANCE, CSPConfig, Candidate, conflict_pairs, satisfies, solve)

ASPECTS = ("methodology", "results", "limitations")
EXAMINERS = ("research_methodologist", "research_critic", "technical_examiner")
DIFFICULTIES = ("justify", "probe", "challenge")
VOCAB = "sample design validity bias metric baseline novelty claim gap threat replication alternative".split()


def make(key, aspect="methodology", difficulty="probe", examiner="research_methodologist", text=None,
         span=None, quotes=1, literature=False, valid=True, category="methodology"):
    return Candidate(key, aspect, category, difficulty, examiner, text or f"why {key} question {key}?", span,
                     quotes, literature, valid)


def brute_force(candidates, config):
    """
    Independent reference: at each balance level (strictest first), every
    subset of the valid candidates; the best is the largest size, then the
    highest value, then the lexicographically smallest key set.
    """
    valid = [c for c in candidates if c.valid]
    conflicts = conflict_pairs(valid, config)
    for level in range(len(config.relaxation_order) + 1):
        active = set(BALANCE) - set(config.relaxation_order[:level])
        options = [(len(subset), sum(c.value for c in subset), tuple(sorted(c.key for c in subset)))
                   for size in range(1, len(valid) + 1) for subset in itertools.combinations(valid, size)
                   if satisfies(list(subset), valid, active, config, conflicts)]
        if options:
            best = min(options, key=lambda o: (-o[0], -o[1], o[2]))
            return level, best
    return None, None


def random_pool(seed):
    rng = random.Random(seed)
    pool = []
    for i in range(rng.randint(1, 11)):
        pool.append(make(f"c{i:02d}", rng.choice(ASPECTS), rng.choice(DIFFICULTIES), rng.choice(EXAMINERS),
                         text=" ".join(rng.sample(VOCAB, 4)), span=(1, rng.randint(0, 3), 9) if rng.random() < 0.3 else None,
                         quotes=rng.randint(1, 3), literature=rng.random() < 0.4, valid=rng.random() < 0.9,
                         category=rng.choice(("methodology", "results"))))
    return pool


@pytest.mark.parametrize("seed", range(150))
def test_the_solver_matches_exhaustive_brute_force(seed):
    pool = random_pool(seed)
    config = CSPConfig(max_total=random.Random(seed).randint(2, 6), max_per_aspect=2)
    result = solve(pool, config)
    level, expected = brute_force(pool, config)
    if expected is None:
        assert result.keys == []
        return
    assert result.relaxed == list(config.relaxation_order[:level])
    assert result.size == expected[0] and tuple(sorted(result.keys)) == expected[2]
    assert result.objective["value"] == expected[1]


@pytest.mark.parametrize("seed", range(60))
def test_hard_constraints_always_hold(seed):
    pool = random_pool(1000 + seed)
    config = CSPConfig(max_total=5, max_per_aspect=2)
    result = solve(pool, config)
    chosen = [c for c in pool if c.key in result.keys]
    valid = [c for c in pool if c.valid]
    conflicts = conflict_pairs(valid, config)
    assert all(c.valid for c in chosen) and len(chosen) == len(set(result.keys)) <= 5
    for aspect in ASPECTS:
        assert sum(1 for c in chosen if c.aspect == aspect) <= 2
    keys = result.keys
    assert not any(frozenset((a, b)) in conflicts for i, a in enumerate(keys) for b in keys[i + 1:])


def test_invalid_candidates_are_never_selected_even_if_they_score_best():
    pool = [make("a", quotes=3, literature=True, valid=False), make("b", quotes=1)]
    assert solve(pool).keys == ["b"]


def test_duplicates_by_wording_or_by_evidence_are_exclusive():
    same_words = [make("a", text="Why did you choose convenience sampling here?"),
                  make("b", text="Why did you choose convenience sampling here instead?")]
    same_span = [make("c", span=(2, 0, 40), text="How valid is the design?"),
                 make("d", span=(2, 0, 40), text="What threatens internal validity?")]
    assert len(solve(same_words).keys) == 1 and len(solve(same_span).keys) == 1
    other_category = [make("e", span=(2, 0, 40)), make("f", span=(2, 0, 40), category="results",
                                                       text="different words?", examiner="research_critic")]
    assert len(solve(other_category).keys) == 2


def test_caps_per_aspect_and_total():
    pool = [make(f"m{i}", text=f"question number {i} about {VOCAB[i]}?", examiner=EXAMINERS[i % 3],
                 difficulty=DIFFICULTIES[1 + i % 2]) for i in range(6)]
    assert solve(pool).size == 4                                          # at most 4 per aspect
    assert solve(pool, CSPConfig(max_total=3)).size == 3


def test_examiner_cap_uses_the_actual_set_size():
    # 3 methodologist + 1 critic candidates: k=4 would need <= 2 per examiner -> impossible; k=3 also needs
    # <= 2 methodologist; so the solver picks 3 (2 methodologist + 1 critic), not 4, at the strict level.
    pool = [make("m1", text="alpha?"), make("m2", text="beta?"), make("m3", text="gamma?"),
            make("c1", examiner="research_critic", text="delta?")]
    result = solve(pool)
    chosen = [c for c in pool if c.key in result.keys]
    assert result.relaxed == [] and result.size == 3
    assert sum(1 for c in chosen if c.examiner == "research_methodologist") <= math.ceil(result.size / 2)


def test_balance_is_relaxed_in_order_with_notices_and_never_breaks_hard_constraints():
    only_justify = [make("a", difficulty="justify", text="one?"), make("b", difficulty="justify", text="two?",
                                                                       examiner="research_critic")]
    result = solve(only_justify)
    assert result.relaxed == ["B3"] and result.size == 2                  # 2 justify > floor(2/2): B3 relaxed
    assert any("Relaxed B3" in notice for notice in result.notices)
    single_examiner = [make("a", text="one?"), make("b", text="two?", aspect="results")]
    result = solve(single_examiner)
    assert result.size == 2 and "B2" in result.relaxed                    # one examiner can't be <= ceil(2/2)=1


def test_a_smaller_balanced_set_beats_a_larger_unbalanced_one():
    pool = [make("m1", text="alpha?"), make("m2", text="beta?"), make("m3", text="gamma?"),
            make("c1", examiner="research_critic", text="delta?")]
    result = solve(pool)
    assert result.relaxed == [] and result.size == 3


def test_coverage_prefers_every_aspect_and_harder_questions():
    pool = [make("m1", difficulty="justify", text="one?"), make("m2", difficulty="challenge", text="two?",
                                                                examiner="research_critic"),
            make("r1", aspect="results", difficulty="probe", examiner="technical_examiner", text="three?")]
    result = solve(pool, CSPConfig(max_total=2), aspect_order=("methodology", "results"))
    assert set(result.keys) == {"m2", "r1"} and result.keys[0] == "m2"


def test_deterministic_and_empty_inputs():
    pool = random_pool(7)
    assert solve(pool).keys == solve(list(reversed(pool))).keys
    assert solve([]).keys == [] and solve([make("x", valid=False)]).notices


# --- Production size and limits (CSP version 2) ------------------------------------------------------------

from backend.modules.viva_questions.csp import NODE_BUDGET  # noqa: E402

ALL_ASPECTS = ("contributions", "limitations", "literature_gap", "methodology", "research_problem", "results",
               "technical_design")
WIDE_VOCAB = VOCAB + "power scope ethics".split()


def production_pool(seed, examiner=None, difficulty=None, aspects=ALL_ASPECTS):
    """7 aspects x 6 candidates = 42, the largest pool CP10b can produce."""
    rng = random.Random(seed)
    return [make(f"{aspect}:{i:02d}", aspect, difficulty or rng.choice(DIFFICULTIES), examiner or rng.choice(EXAMINERS),
                 text=" ".join(rng.sample(WIDE_VOCAB, 5)), quotes=rng.randint(1, 3), literature=rng.random() < 0.4)
            for aspect in aspects for i in range(6)]


def check_complete(result, pool, config=CSPConfig()):
    """The result obeys every hard constraint and every balance constraint it did not relax."""
    chosen = [c for c in pool if c.key in result.keys]
    valid = [c for c in pool if c.valid]
    active = set(BALANCE) - set(result.relaxed)
    assert satisfies(chosen, valid, active, config, conflict_pairs(valid, config))
    assert len(chosen) <= config.max_total
    assert all(sum(1 for c in chosen if c.aspect == a) <= config.max_per_aspect for a in {c.aspect for c in pool})
    return chosen


def no_better_single_swap(result, pool, config=CSPConfig()):
    """Independent check at full size: no one-for-one swap gives a valid set with a better (value, tie-break)."""
    valid = sorted((c for c in pool if c.valid), key=lambda c: c.key)
    conflicts = conflict_pairs(valid, config)
    active = set(BALANCE) - set(result.relaxed)
    chosen = [c for c in valid if c.key in result.keys]
    current_value = sum(c.value for c in chosen)
    current_keys = tuple(sorted(c.key for c in chosen))
    for out in chosen:
        for into in valid:
            if into in chosen:
                continue
            swapped = [c for c in chosen if c is not out] + [into]
            if satisfies(swapped, valid, active, config, conflicts):
                value = sum(c.value for c in swapped)
                keys = tuple(sorted(c.key for c in swapped))
                assert value < current_value or (value == current_value and keys > current_keys), (out.key, into.key)


@pytest.mark.parametrize("seed", range(8))
def test_full_production_size_is_solved_optimally_within_the_budget(seed):
    pool = production_pool(seed)
    result = solve(pool)
    assert result.objective["status"] == "optimal" and result.objective["nodes"] <= NODE_BUDGET
    assert result.size == 16 and result.relaxed == []
    check_complete(result, pool)
    no_better_single_swap(result, pool)
    assert solve(list(reversed(pool))).keys == result.keys                  # input order never matters


def test_full_size_relaxation_case_one_examiner_all_justify():
    pool = production_pool(3, examiner="research_critic", difficulty="justify")
    result = solve(pool)
    assert result.objective["status"] == "optimal" and result.objective["nodes"] <= NODE_BUDGET
    assert result.relaxed == ["B3", "B2"] and result.size == 16
    assert {c.aspect for c in check_complete(result, pool)} == set(ALL_ASPECTS)   # B1 still holds
    assert any("Relaxed B3" in n for n in result.notices) and any("Relaxed B2" in n for n in result.notices)


def test_full_size_two_examiners_only():
    pool = [make(c.key, c.aspect, c.difficulty, EXAMINERS[i % 2], c.text, None, c.thesis_quotes, c.verified_literature)
            for i, c in enumerate(production_pool(4))]
    result = solve(pool)
    assert result.objective["status"] == "optimal" and result.size == 16
    assert "B1" not in result.relaxed                       # every aspect is still covered
    check_complete(result, pool)


@pytest.mark.parametrize("seed", range(40))
def test_production_limits_match_brute_force(seed):
    """max_total 16 and max_per_aspect 4 actually bind: up to 13 candidates over 2-3 aspects."""
    rng = random.Random(5000 + seed)
    aspects = ASPECTS[:rng.randint(2, 3)]
    pool = [make(f"c{i:02d}", rng.choice(aspects), rng.choice(DIFFICULTIES), rng.choice(EXAMINERS),
                 text=" ".join(rng.sample(VOCAB, 4)), quotes=rng.randint(1, 3), literature=rng.random() < 0.4)
            for i in range(rng.randint(8, 13))]
    config = CSPConfig()                                                    # the production defaults
    result = solve(pool, config)
    level, expected = brute_force(pool, config)
    assert result.relaxed == list(config.relaxation_order[:level])
    assert result.size == expected[0] and tuple(sorted(result.keys)) == expected[2]
    assert result.objective["value"] == expected[1] and result.objective["status"] == "optimal"


def test_the_node_budget_never_yields_an_unchecked_set():
    pool = production_pool(3, examiner="research_critic", difficulty="justify")
    exhausted = solve(pool, CSPConfig(node_budget=1))
    assert exhausted.keys == [] and exhausted.objective["status"] == "budget_exhausted"
    assert "node budget" in exhausted.notices[0]
    for budget in (40, 200, 2_000):
        result = solve(pool, CSPConfig(node_budget=budget))
        status = result.objective["status"]
        assert status in ("budget_exhausted", "budget_reached", "optimal")
        if result.keys:
            check_complete(result, pool, CSPConfig(node_budget=budget))
        if status == "budget_reached":
            assert any("not proven optimal" in n for n in result.notices)
    assert solve(pool, CSPConfig(node_budget=200)).keys == solve(pool, CSPConfig(node_budget=200)).keys  # deterministic


def test_the_configuration_is_versioned_with_the_budget():
    stored = CSPConfig().as_dict()
    assert stored["version"] == 2 and stored["node_budget"] == NODE_BUDGET
    assert (stored["max_total"], stored["max_per_aspect"], stored["max_candidates_per_aspect"]) == (16, 4, 6)

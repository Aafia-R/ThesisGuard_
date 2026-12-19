"""
Progress and readiness report (pure).

Evidence only (changed 2026-12-04). The displayed numbers come from what the student
actually demonstrated, never from model priors or the BKT learning bump:

  answer score         strong 1, partial 0.5, weak 0
  score per aspect     the mean answer score of that aspect; an aspect never
                       assessed scores 0 and is reported as NOT ASSESSED
  readiness            the mean aspect score over ALL the session's aspects,
                       so unanswered areas pull it down (coverage x quality).
                       All-weak answers give 0; all-strong answers on every
                       aspect give 1.
  readiness shown      only from MIN_ANSWERS_FOR_READINESS assessed answers
                       (fewer is too little evidence: band 'not_enough_answers')
  bands                < 0.40 needs work, < 0.70 developing, otherwise ready
                       (for assessed aspects only)

The BKT estimate P(K) still drives the adaptive choice of questions (Expectimax)
and is reported per aspect as `bkt_mastery`, but it is not the readiness figure:
its prior (0.30) and learning bump would credit a student who only said "I don't know".
  study areas          assessed aspects below 'ready', weakest first, with the
                       expected answer points the student's answers missed

NONE OF THESE NUMBERS IS EMPIRICALLY CALIBRATED. They follow from assumed
BKT parameters and an AI evaluator's judgements; the report says so.
"""

READY, DEVELOPING = 0.70, 0.40
ANSWER_SCORE = {"strong": 1.0, "partial": 0.5, "weak": 0.0}
MIN_ANSWERS_FOR_READINESS = 5
CALIBRATION_NOTICE = (
    "These estimates are NOT calibrated: they come from assumed model parameters and AI-evaluated answers, and "
    "have not been compared with real viva outcomes. Use them to decide what to practise, not to predict a result.")


def band(p: float) -> str:
    return "ready" if p >= READY else "developing" if p >= DEVELOPING else "needs_work"


def build(config: dict, mastery: dict, observations: dict, aspects: list[str], turns: list, points: dict) -> dict:
    """`points`: candidate id -> its expected answer points."""
    p_init = config["bkt"]["p_init"]
    per_aspect = []
    for aspect in aspects:
        counts = observations.get(aspect, {})
        answered = sum(counts.get(o, 0) for o in ANSWER_SCORE)
        score = sum(ANSWER_SCORE[o] * counts.get(o, 0) for o in ANSWER_SCORE) / answered if answered else 0.0
        per_aspect.append({"aspect": aspect, "mastery": round(score, 4), "assessed": answered > 0,
                           "bkt_mastery": round(mastery.get(aspect, p_init), 4),
                           "answers": answered, "outcomes": {o: counts.get(o, 0) for o in ("strong", "partial", "weak")},
                           "band": band(score) if answered else "not_assessed"})
    assessed = [a for a in per_aspect if a["assessed"]]
    readiness = round(sum(a["mastery"] for a in per_aspect) / len(per_aspect), 4) if per_aspect else None
    answers_evaluated = sum(a["answers"] for a in per_aspect)

    missed: dict[str, list[str]] = {}
    for turn in turns:
        if turn.outcome is None or turn.outcome == "strong":
            continue
        expected = points.get(turn.candidate_id, [])
        addressed = set(turn.addressed_points or [])
        for index, point in enumerate(expected):
            if index not in addressed and point not in missed.setdefault(turn.aspect, []):
                missed[turn.aspect].append(point)
    study = [{"aspect": a["aspect"], "mastery": a["mastery"], "missed_points": missed.get(a["aspect"], [])[:5]}
             for a in sorted(assessed, key=lambda a: a["mastery"]) if a["band"] != "ready"]

    return {
        "readiness_score": readiness,
        "readiness_band": ("not_assessed" if readiness is None or not assessed
                           else "not_enough_answers" if answers_evaluated < MIN_ANSWERS_FOR_READINESS
                           else band(readiness)),
        "readiness_available": readiness is not None and answers_evaluated >= MIN_ANSWERS_FOR_READINESS,
        "min_answers_for_readiness": MIN_ANSWERS_FOR_READINESS,
        "aspects_assessed": len(assessed),
        "aspects_total": len(per_aspect),
        "aspects": per_aspect,
        "strengths": [a["aspect"] for a in assessed if a["band"] == "ready"],
        "weaknesses": [a["aspect"] for a in assessed if a["band"] == "needs_work"],
        "not_assessed": [a["aspect"] for a in per_aspect if not a["assessed"]],
        "study_areas": study,
        "answers_evaluated": sum(1 for t in turns if t.outcome is not None),
        "calibrated": False,
        "calibration_notice": CALIBRATION_NOTICE,
        "parameters": {"bkt": config["bkt"], "utility": config["utility"], "depth": config["depth"]},
    }

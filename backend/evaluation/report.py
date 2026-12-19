"""The CP9 report: every metric against the frozen plan (no interpretation added)."""

from backend.evaluation.plan import REPORTED, THRESHOLDS, passes


def _format(value) -> str:
    if value is None:
        return "not measured"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def verdicts(computed: dict) -> dict[str, bool | None]:
    return {name: passes(name, computed.get(name)) for name in THRESHOLDS}


def markdown(manifest: dict, computed: dict) -> str:
    lines = [
        f"# CP9 evaluation: {manifest['model']}",
        "",
        "**Synthetic theses only.** These numbers say nothing about real theses (gate G1).",
        "",
        f"- Plan v{manifest['plan_version']} (sha256 `{manifest['plan_sha256'][:16]}…`), gold v{manifest['gold_version']}",
        f"- Destination `{manifest['destination']}`, context window {manifest['context_window_tokens']} tokens"
        + (f", scripted mode `{manifest['fake_mode']}`" if manifest.get("fake_mode") else ""),
        f"- {len(manifest['theses'])} theses × {len(manifest['aspects'])} aspects × {manifest['repeats']} repeat(s); "
        f"{manifest['model_calls']} model calls; commit `{manifest['commit'][:12]}`",
        "",
        "## Thresholds (fixed before any output was seen)",
        "",
        "| Metric | Kind | Value | Threshold | Result |",
        "|---|---|---|---|---|",
    ]
    for name, (operator, target) in THRESHOLDS.items():
        kind = "human" if name.startswith("human_") else "automatic"
        verdict = passes(name, computed.get(name))
        result = "pending" if verdict is None else ("pass" if verdict else "**FAIL**")
        lines.append(f"| `{name}` | {kind} | {_format(computed.get(name))} | {operator} {target} | {result} |")
    lines += ["", "## Reported (no threshold)", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| `{name}` | {_format(computed.get(name))} |" for name in REPORTED]
    lines += ["", "Automatic citation accuracy and fact coverage measure quote/gold-sentence OVERLAP only. "
              "Whether quotes support statements is judged by a person (grading_sheet.csv, "
              "grading_rubric.txt; keep grading_key.json closed until grading is done).", ""]
    return "\n".join(lines)

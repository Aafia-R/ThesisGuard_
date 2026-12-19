"""
Speech normalisation: turn a written question into text that sounds natural when read aloud
(2026-12-04).

The question shown on screen stays exactly as stored. Only the copy handed to the speech
engine is cleaned, so the examiner never reads out markdown, source labels, page
references, citations, URLs or symbols such as "p < .001" or "→".

Deterministic and conservative: it only removes or spells out things a person would never
say literally. It never adds content.
"""

import re

_DIGIT_WORDS = "zero one two three four five six seven eight nine".split()

# (pattern, replacement), applied in order. Case-insensitive unless noted.
_RULES: list[tuple[re.Pattern, str]] = []


def _rule(pattern: str, replacement: str, flags: int = re.IGNORECASE) -> None:
    _RULES.append((re.compile(pattern, flags), replacement))


# --- layout and markup --------------------------------------------------------------------
_rule(r"https?://\S+|www\.\S+", "")                                   # URLs
_rule(r"\bdoi:\s*\S+|\b10\.\d{4,9}/\S+", "")                           # DOIs
_rule(r"^\s*(?:[-*•▪◦]|\d{1,2}[.)])\s+", "", re.MULTILINE)            # bullets, "1." "2)"
_rule(r"^\s*#{1,6}\s*", "", re.MULTILINE)                              # markdown headings
_rule(r"(\*\*|__|`|~~)", "")                                           # bold, code, strike
_rule(r"(?<!\w)[*_](\S[^*_]*?)[*_](?!\w)", r"\1")                     # *italic* / _italic_
_rule(r"[«»“”„\"]", "")                                                # quote marks (no sound)

# --- references the student should not hear ----------------------------------------------
_rule(r"\[(?:[DW]\d+(?:\s*[,;–-]\s*[DW]?\d+)*)\]", "")                 # [D1] [W2, W3]
_rule(r"\((?:[DW]\d+(?:\s*[,;]\s*[DW]\d+)*)\)", "")                    # (D1)
_rule(r"\b[DW]\d+\b(?=[\s,.;:?!)]|$)", "", 0)                         # bare D1 / W2 (upper case only)
_rule(r"\(\s*(?:p|pp|page|pages)\.?\s*\d+(?:\s*[-–]\s*\d+)?\s*\)", "")  # (p. 8) (pp. 8-9)
_rule(r",?\s*\b(?:on\s+)?(?:p|pp)\.\s*\d+(?:\s*[-–]\s*\d+)?\b", "")     # ", p. 8"
_rule(r"\(\s*[A-Z][\w'’-]+(?:\s+(?:et al\.?|and|&)\s*(?:[A-Z][\w'’-]+)?)?,?\s*\d{4}[a-z]?\s*\)", "", 0)  # (Smith et al., 2020)
_rule(r"\(\s*\d{4}[a-z]?\s*\)", "")                                    # (2020)
_rule(r"§\s*(\d+(?:\.\d+)*)", r"section \1")                           # §3.2

# --- abbreviations --------------------------------------------------------------------------
_rule(r"\be\.g\.,?", "for example,")
_rule(r"\bi\.e\.,?", "that is,")
_rule(r"\betc\.", "and so on")
_rule(r"\bet al\.?", "and colleagues")
_rule(r"\bvs\.?(?=\s)", "versus")
_rule(r"\bapprox\.", "approximately")
_rule(r"\bcf\.", "compare")
_rule(r"\bFig\.\s*", "Figure ", 0)
_rule(r"\bEq\.\s*", "Equation ", 0)
_rule(r"\bSec\.\s*", "Section ", 0)
_rule(r"\bw\.r\.t\.", "with respect to")

# --- symbols ---------------------------------------------------------------------------------
_rule(r"\s*(?:→|=>|->)\s*", " leads to ")
_rule(r"\s*≥\s*", " greater than or equal to ")
_rule(r"\s*≤\s*", " less than or equal to ")
_rule(r"\s*≠\s*", " not equal to ")
_rule(r"\s*≈\s*", " approximately ")
_rule(r"\s*±\s*", " plus or minus ")
_rule(r"(?<=\d)\s*×\s*(?=\d)", " times ")
_rule(r"(?<=\d)\s*%", " percent")
_rule(r"\s+&\s+", " and ")
_rule(r"~\s*(?=\d)", "about ")
_rule(r"\s*<\s*", " less than ")
_rule(r"\s*>\s*", " greater than ")
_rule(r"\s*=\s*", " equals ")
_rule(r"\band/or\b", "or")
_rule(r"(?<=\w)/(?=\w)", " or ")                                       # pre/post
_rule(r"χ\s*²|chi\^?2\b", "chi-squared")
_rule(r"(?<=\w)²", " squared")
_rule(r"α", "alpha")
_rule(r"β", "beta")
_rule(r"μ", "mu")
_rule(r"σ", "sigma")
_rule(r"Δ|δ", "change in ")


# --- technical terms the speech engine mispronounces (2026-12-19) ---------------------------
# Mixed-case acronyms ("DDoS", "IoT") are read as odd words by the voice, so they get a
# phonetic spelling. Case-sensitive and whole-word only. Add new terms here.
PRONUNCIATIONS: dict[str, str] = {
    "DDoS": "dee-doss",
    "DoS": "doss",
    "IoT": "I O T",
    "IIoT": "industrial I O T",
    "NoSQL": "no sequel",
    "MySQL": "my sequel",
    "PostgreSQL": "post gres Q L",
    "SQLite": "sequel light",
    "SQL": "sequel",
    "JSON": "jay-son",
    "GUI": "gooey",
    "OAuth": "oh auth",
    "macOS": "mac O S",
    "iOS": "eye O S",
    "LoRa": "lora",
    "LoRaWAN": "lora wan",
    "GitHub": "git hub",
    "PyTorch": "pie torch",
    "TensorFlow": "tensor flow",
    "XGBoost": "X G boost",
    "k-NN": "K nearest neighbours",
    "kNN": "K nearest neighbours",
    "WiFi": "wi-fi",
    "Wi-Fi": "wi-fi",
    "SaaS": "sass",
    "PaaS": "pass",
    "IaaS": "eye-as",
    "DevOps": "dev ops",
    "YOLO": "yo-low",
}
# All-capital acronyms that ARE said as a word; every other 2-6 letter all-capital token
# (LSTM, CNN, API, IDS, CPU, SVM, ...) is spelled out letter by letter.
SAID_AS_WORD = frozenset("""
NASA NATO LASER RADAR SONAR SCADA COVID UNESCO UNICEF RAM ROM GIF PIN CAPTCHA ASCII
FIFA OPEC AIDS SARS LAN WAN VLAN SIM BERT LIME SHAP SMOTE ADAM RAG
""".split())

_PRONUNCIATION = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(term) for term in sorted(PRONUNCIATIONS, key=len, reverse=True))
    + r")(?!\w)")
_ACRONYM = re.compile(r"(?<!\w)([A-Z]{2,6})(?!\w)")


def _spell(match: re.Match) -> str:
    word = match.group(1)
    return word if word in SAID_AS_WORD else " ".join(word)


def _leading_point(match: re.Match) -> str:
    """'.001' -> 'point zero zero one' (as in 'p less than .001')."""
    return "point " + " ".join(_DIGIT_WORDS[int(d)] for d in match.group(1))


_LEADING_POINT = re.compile(r"(?<![\w.])\.(\d{1,4})\b")
_EMPTY_BRACKETS = re.compile(r"\(\s*[,;]?\s*\)|\[\s*\]")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:?!])")
_DOUBLE_PUNCT = re.compile(r"([,;:])\s*([,.;:?!])")
_SPACES = re.compile(r"\s+")


def for_speech(text: str) -> str:
    """The text as an examiner would say it. Falls back to the original if cleaning empties it."""
    if not text:
        return ""
    spoken = text
    for pattern, replacement in _RULES:
        spoken = pattern.sub(replacement, spoken)
    spoken = _LEADING_POINT.sub(_leading_point, spoken)
    spoken = _PRONUNCIATION.sub(lambda match: PRONUNCIATIONS[match.group(1)], spoken)
    spoken = _ACRONYM.sub(_spell, spoken)
    spoken = _EMPTY_BRACKETS.sub("", spoken)
    spoken = _SPACES.sub(" ", spoken)
    spoken = _SPACE_BEFORE_PUNCT.sub(r"\1", spoken)
    spoken = _DOUBLE_PUNCT.sub(r"\2", spoken)
    spoken = spoken.strip(" ,;:")
    return spoken or text.strip()

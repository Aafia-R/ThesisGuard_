"""
Per-document BM25 (Okapi) keyword retrieval. Pure Python, no dependencies.

Statistics (document frequency, average length) come ONLY from the chunks of
one thesis: other students' theses can never influence a ranking.

Parameters are the standard textbook values (k1=1.2, b=0.75) and are NOT
tuned on any evaluation set.

Indexing-only text clean-up (evidence always refers to the untouched text):
  * words broken across lines with a hyphen are rejoined ("experi-\\nment");
  * boilerplate lines (a short line repeated on most pages, e.g. a running
    header) are left out of the token stream.

Relevance is NOT proof: a high BM25 score only means shared vocabulary.
"""

import math
import re
import unicodedata
from collections import Counter

K1 = 1.2
B = 0.75

_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
_HYPHENATED_BREAK = re.compile(r"(\w)-\n\s*(\w)")

STOPWORDS = frozenset("""
a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had
has have having he her here hers herself him himself his how i if in into is it its itself just
me more most my myself no nor not now of off on once only or other our ours ourselves out over own
same she should so some such than that the their theirs them themselves then there these they this
those through to too under until up very was we were what when where which while who whom why will
with would you your yours yourself yourselves s t
""".split())


def stem(token: str) -> str:
    """
    A small, predictable suffix stripper (an S-stemmer plus -ing/-ed and a
    final -e), so that sample/samples/sampled/sampling share one stem.
    Deliberately conservative: it never removes more than one suffix group.
    """
    if len(token) <= 3:
        return token
    if token.endswith("ies") and not token.endswith(("eies", "aies")):
        token = token[:-3] + "y"
    elif token.endswith("es") and not token.endswith(("aes", "ees", "oes", "ss")) and len(token) > 4:
        token = token[:-1]
    elif token.endswith("s") and not token.endswith(("us", "ss", "is")):
        token = token[:-1]
    if token.endswith("ing") and len(token) > 5:
        token = token[:-3]
    elif token.endswith("ed") and len(token) > 4:
        token = token[:-2]
    if token.endswith("e") and len(token) > 4:
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    tokens = []
    for match in _WORD.finditer(text):
        token = unicodedata.normalize("NFKC", match.group(0)).lower().replace("’", "'")
        if token.endswith("'s"):
            token = token[:-2]
        if token and token not in STOPWORDS:
            tokens.append(stem(token))
    return tokens


def boilerplate_lines(page_texts: list[str]) -> frozenset[str]:
    """Short lines repeated on at least half the pages (and at least 3)."""
    if len(page_texts) < 3:
        return frozenset()
    counts = Counter()
    for text in page_texts:
        lines = {line.strip() for line in text.splitlines()}
        counts.update(line for line in lines if 0 < len(line) <= 80 and any(c.isalpha() for c in line))
    threshold = max(3, math.ceil(len(page_texts) / 2))
    return frozenset(line for line, count in counts.items() if count >= threshold)


def index_text(text: str, boilerplate: frozenset[str]) -> str:
    text = _HYPHENATED_BREAK.sub(r"\1\2", text)
    if boilerplate:
        text = "\n".join(line for line in text.splitlines() if line.strip() not in boilerplate)
    return text


class BM25Index:
    def __init__(self, documents: list[list[str]]):
        self.term_counts = [Counter(tokens) for tokens in documents]
        self.lengths = [len(tokens) for tokens in documents]
        self.count = len(documents)
        self.average_length = (sum(self.lengths) / self.count) if self.count else 0.0
        frequencies = Counter()
        for counts in self.term_counts:
            frequencies.update(counts.keys())
        self.idf = {
            term: math.log(1 + (self.count - df + 0.5) / (df + 0.5))
            for term, df in frequencies.items()
        }

    def scores(self, query_tokens: list[str]) -> list[float]:
        terms = [term for term in dict.fromkeys(query_tokens) if term in self.idf]
        results = []
        for counts, length in zip(self.term_counts, self.lengths):
            score = 0.0
            norm = K1 * (1 - B + B * (length / self.average_length if self.average_length else 0))
            for term in terms:
                tf = counts.get(term, 0)
                if tf:
                    score += self.idf[term] * tf * (K1 + 1) / (tf + norm)
            results.append(score)
        return results

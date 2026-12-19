"""
Deterministic, multi-signal section detection.

Pipeline (each step is explainable; every score change adds an evidence tag):

 1. Rows      - native pages: layout rows (font size, bold, position, gaps)
                anchored to exact offsets in the canonical page text;
                OCR pages: lines of the canonical OCR text (no layout).
 2. Profile   - this document's body font size and typical line gap.
                All typography signals are RELATIVE to this profile.
 3. Noise     - running headers/footers, page numbers, captions, table-of-
                contents entries, over-long lines: never headings.
 4. Merge     - "CHAPTER 3" + "RESEARCH DESIGN" on two lines -> one heading.
 5. Score     - numbering, relative size, bold, caps, isolation, length,
                vocabulary (weak), printed-TOC match; table-like rows,
                sentences and numeric-heavy lines are negative evidence.
 6. Document  - styles also used for paragraphs are penalised; consistent
                heading styles and numbering sequences are rewarded.
 7. Bookmarks - if plausible, each bookmark is matched to its heading text
                (combined evidence); unmatched ones are kept as uncertain.
 8. Levels    - from numbering depth, else from this document's style tiers.
 9. Spans     - boundaries, empty-span removal, parent/child tree.

Scores are relative detection scores for ranking and thresholds, NOT
calibrated probabilities.
"""

import difflib
import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from backend.modules.documents.structure import numbering as num
from backend.modules.documents.structure.spans import (
    assign_boundaries,
    span_has_text,
    validate_sections,
)
from backend.modules.documents.structure.types import (
    BOOKMARK,
    BOOKMARK_ONLY,
    COMBINED,
    MIN_CONFIDENCE,
    NATIVE,
    NATIVE_LAYOUT,
    OCR,
    OCR_CONFIDENCE_CAP,
    OCR_TEXT,
    Bookmark,
    LayoutRow,
    PageInput,
    SectionDraft,
)
from backend.modules.documents.structure.vocabulary import classify_title, normalise_title

_CAPTION = re.compile(
    r"^(fig(ure)?|tab(le)?|chart|graph|plot|equation|eq|algorithm|listing|"
    r"plate|scheme|exhibit|diagram|photo|map)\.?\s*[0-9IVXivx]+([\.\-–:][0-9]+)*\b",
    re.IGNORECASE,
)
_PAGE_NUMBER = re.compile(
    r"^(page\s*)?([0-9]{1,4}|[ivxlc]{1,7})(\s*(of|/)\s*[0-9]{1,4})?$", re.IGNORECASE
)
# A contents entry: title, a leader (dots, ellipsis or wide space), page number.
# Kept free of nested open-ended quantifiers so long lines cannot trigger
# slow backtracking; _is_toc_line also pre-checks the last character.
_TOC_LINE = re.compile(
    r"^(?P<title>\S.*?)(?:\s*(?:\.{3,}|…+|(?:\. ){3,})\s*|\s{3,}|\t+)"
    r"(?P<page>[0-9]{1,4}|[ivxlc]{1,7})$",
    re.IGNORECASE,
)
_ENDS_WITH_PAGE_NUMBER = re.compile(r"(?:[0-9]|[ivxlc])$", re.IGNORECASE)
_REFERENCE_ENTRY = re.compile(
    r"^\[\d+\]|^\d+\.\s+\S+,\s|\bet al\b|\(?\b(19|20)\d{2}[a-z]?\b\)?", re.IGNORECASE
)
_TERMINAL_PUNCT = (".", ":", ";", "?", "!", ",")

_NUMBERING_WEIGHT = {
    num.CHAPTER_WORD: 0.40,
    num.APPENDIX: 0.35,
    num.DECIMAL: 0.30,
    num.ROMAN: 0.25,
    num.LETTER: 0.15,
}


@dataclass
class _Row:
    page: int
    text: str
    start: int | None
    end: int | None
    source: str
    layout: LayoutRow | None = None
    height: float | None = None
    gap_above: float | None = None
    blank_before: bool = False
    noise: str | None = None
    aligned: bool = False
    merged: bool = False


@dataclass
class _Candidate:
    row: _Row
    numbering: num.Numbering | None
    title: str
    score: float
    evidence: list[str] = field(default_factory=list)
    section_type: str | None = None
    style: tuple | None = None
    level: int | None = None
    used_by_bookmark: bool = False


@dataclass
class _Profile:
    body_size: float
    line_gap: float
    layout_pages: int
    ocr_pages: int


# --- 1. Rows ----------------------------------------------------------------------


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _normalise_with_map(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace; map[i] = index in `text` of normalised char i."""
    chars, mapping, previous_space = [], [], True

    for index, char in enumerate(text):
        if char.isspace():
            if not previous_space:
                chars.append(" ")
                mapping.append(index)
            previous_space = True
        else:
            chars.append(char)
            mapping.append(index)
            previous_space = False

    return "".join(chars), mapping


def _layout_rows(page: PageInput, region_length: int) -> list[_Row]:
    normalised, mapping = _normalise_with_map(page.text[:region_length])
    rows, cursor, previous = [], 0, None

    for layout in page.layout_rows or []:
        target = _collapse(layout.text)
        position = normalised.find(target, cursor) if target else -1
        if position < 0 and target:
            position = normalised.find(target)

        if position >= 0:
            start = mapping[position]
            end = mapping[position + len(target) - 1] + 1
            cursor = position + len(target)
        else:
            start = end = None

        rows.append(_Row(
            page=page.page_number, text=target, start=start, end=end, source=NATIVE,
            layout=layout, height=page.height,
            gap_above=(layout.y0 - previous.y1) if previous else None,
        ))
        previous = layout

    return rows


def _text_rows(page: PageInput, base: int) -> list[_Row]:
    rows, offset, blank_before = [], base, True

    for line in page.text[base:].split("\n"):
        stripped = line.strip()
        if stripped:
            lead = len(line) - len(line.lstrip())
            rows.append(_Row(
                page=page.page_number, text=_collapse(stripped),
                start=offset + lead, end=offset + lead + len(stripped),
                source=OCR, blank_before=blank_before,
            ))
            blank_before = False
        else:
            blank_before = True
        offset += len(line) + 1

    return rows


def _collect_rows(pages: list[PageInput]) -> list[_Row]:
    rows = []

    for page in pages:
        if page.text_source == "native" and page.layout_rows:
            rows += _layout_rows(page, len(page.text))
        elif page.text_source == "ocr":
            rows += _text_rows(page, 0)
        elif page.text_source == "native_and_ocr":
            native_length = len(page.native_text.strip())
            if page.layout_rows:
                rows += _layout_rows(page, native_length)
            rows += _text_rows(page, native_length + 2)
        # "none", or native without layout: no usable rows.

    return rows


# --- 2. Profile --------------------------------------------------------------------


def _profile(rows: list[_Row], pages: list[PageInput]) -> _Profile:
    weights = Counter()
    for row in rows:
        if row.layout:
            weights[round(row.layout.size * 2) / 2] += len(row.text)

    body = weights.most_common(1)[0][0] if weights else 11.0
    gaps = [
        row.gap_above for row in rows
        if row.layout and row.gap_above and row.gap_above > 0
        and abs(row.layout.size - body) < 0.6
    ]

    return _Profile(
        body_size=body,
        line_gap=statistics.median(gaps) if gaps else body * 0.6,
        layout_pages=sum(1 for p in pages if p.layout_rows),
        ocr_pages=sum(1 for p in pages if p.text_source in ("ocr", "native_and_ocr")),
    )


# --- 3. Noise ----------------------------------------------------------------------


def _repeat_threshold(page_count: int) -> int:
    return max(3, math.ceil(0.3 * page_count))


def _mark_noise(rows: list[_Row], profile: _Profile) -> None:
    for row in rows:
        words = row.text.split()
        if not any(char.isalpha() for char in row.text):
            row.noise = "no_letters"
        elif _CAPTION.match(row.text):
            row.noise = "caption"
        elif len(row.text) > 160 or len(words) > 20:
            row.noise = "too_long"

    # Running headers/footers on native pages: repeated text in the top or
    # bottom 8% of the page (digits ignored, so "Page 3" == "Page 4").
    band_pages = defaultdict(set)
    for row in rows:
        if row.layout and row.height:
            band = _band(row)
            if band:
                if _PAGE_NUMBER.match(row.text):
                    row.noise = "page_number"
                band_pages[(band, re.sub(r"\d+", "#", row.text.lower()))].add(row.page)

    if profile.layout_pages >= 3:
        threshold = _repeat_threshold(profile.layout_pages)
        for row in rows:
            if row.layout and row.height and _band(row):
                key = (_band(row), re.sub(r"\d+", "#", row.text.lower()))
                if len(band_pages[key]) >= threshold:
                    row.noise = row.noise or f"running_{_band(row)}"

    # OCR pages: first/last line page numbers and repeated first/last lines.
    by_page = defaultdict(list)
    for row in rows:
        if row.source == OCR:
            by_page[row.page].append(row)

    edge_keys = defaultdict(set)
    for page, page_rows in by_page.items():
        for edge in {id(page_rows[0]): page_rows[0], id(page_rows[-1]): page_rows[-1]}.values():
            if _PAGE_NUMBER.match(edge.text):
                edge.noise = "page_number"
            edge_keys[re.sub(r"\d+", "#", edge.text.lower())].add(page)

    if len(by_page) >= 3:
        threshold = _repeat_threshold(len(by_page))
        for page_rows in by_page.values():
            for edge in (page_rows[0], page_rows[-1]):
                if len(edge_keys[re.sub(r"\d+", "#", edge.text.lower())]) >= threshold:
                    edge.noise = edge.noise or "running_text"


def _band(row: _Row) -> str | None:
    if row.layout.y0 < 0.08 * row.height:
        return "header"
    if row.layout.y1 > 0.92 * row.height:
        return "footer"
    return None


def _is_toc_line(row: _Row) -> bool:
    if not _ENDS_WITH_PAGE_NUMBER.search(row.text):
        return False
    match = _TOC_LINE.match(row.text)
    if match and any(char.isalpha() for char in match.group("title")):
        return True
    if row.layout and len(row.layout.fragments) >= 2:
        last, before = row.layout.fragments[-1], row.layout.fragments[-2]
        return bool(_PAGE_NUMBER.match(last.text.strip())) and last.x0 - before.x1 > 30
    return False


def _detect_toc(rows: list[_Row]) -> set[str]:
    """Contents pages are used as evidence, never as headings themselves."""
    titles = set()
    by_page = defaultdict(list)
    for row in rows:
        by_page[row.page].append(row)

    for page_rows in by_page.values():
        entries = [row for row in page_rows if not row.noise and _is_toc_line(row)]
        has_title = any(
            normalise_title(row.text) in ("contents", "table of contents") for row in page_rows
        )
        if len(entries) >= 3 or (has_title and len(entries) >= 2):
            for row in page_rows:
                if normalise_title(row.text) in ("contents", "table of contents"):
                    continue
                if row in entries:
                    match = _TOC_LINE.match(row.text)
                    entry_title = match.group("title") if match else " ".join(
                        f.text for f in row.layout.fragments[:-1]
                    )
                    parsed = num.parse_numbering(entry_title.strip())
                    titles.add(normalise_title(parsed.title if parsed and parsed.title else entry_title))
                    titles.add(normalise_title(entry_title))
                row.noise = row.noise or "table_of_contents"

    return titles


# --- 4. Multi-line headings -----------------------------------------------------------


def _is_label_only(text: str) -> bool:
    parsed = num.parse_numbering(text)
    return bool(parsed) and not parsed.title and parsed.kind in (
        num.CHAPTER_WORD, num.APPENDIX, num.DECIMAL
    )


def _merge_multiline(rows: list[_Row], profile: _Profile) -> list[_Row]:
    merged, index = [], 0

    while index < len(rows):
        row = rows[index]
        following = rows[index + 1] if index + 1 < len(rows) else None

        if (
            following is not None and not row.noise and not following.noise
            and following.page == row.page and following.source == row.source
            and row.start is not None and following.start is not None
            and _should_merge(row, following, profile)
        ):
            merged.append(_Row(
                page=row.page, text=f"{row.text} {following.text}",
                start=row.start, end=following.end, source=row.source,
                layout=row.layout, height=row.height, gap_above=row.gap_above,
                blank_before=row.blank_before, merged=True,
            ))
            index += 2
            continue

        merged.append(row)
        index += 1

    return merged


def _should_merge(first: _Row, second: _Row, profile: _Profile) -> bool:
    if _is_label_only(first.text) and len(second.text.split()) <= 12:
        if first.layout is None:
            return True
        gap = second.gap_above or 0
        return gap <= 3 * (first.layout.y1 - first.layout.y0) and (
            second.layout.size >= 0.8 * first.layout.size
        )

    if first.layout and second.layout:
        large = first.layout.size >= 1.3 * profile.body_size
        same_style = (
            first.layout.bold == second.layout.bold
            and abs(first.layout.size - second.layout.size) < 0.5
        )
        close = (second.gap_above or 0) <= 0.6 * (first.layout.y1 - first.layout.y0)
        short = len(first.text.split()) <= 8 and len(second.text.split()) <= 8
        return (
            large and same_style and close and short
            and not first.text.endswith(_TERMINAL_PUNCT)
            and num.parse_numbering(second.text) is None
        )

    return False


# --- 5. Scoring ---------------------------------------------------------------------


def _mark_aligned_rows(rows: list[_Row], profile: _Profile) -> None:
    """Rows whose fragments line up in columns with a neighbouring row."""
    for previous, current in zip(rows, rows[1:]):
        if not (previous.layout and current.layout and previous.page == current.page):
            continue
        if len(previous.layout.fragments) < 2 or len(current.layout.fragments) < 2:
            continue
        if current.layout.y0 - previous.layout.y1 > 2.5 * profile.body_size:
            continue
        starts = [f.x0 for f in previous.layout.fragments]
        matches = sum(
            1 for f in current.layout.fragments if any(abs(f.x0 - x) <= 4 for x in starts)
        )
        if matches >= 2:
            previous.aligned = current.aligned = True


def _score(row: _Row, profile: _Profile, toc_titles: set[str]) -> _Candidate:
    parsed = num.parse_numbering(row.text)
    title = (parsed.title if parsed and parsed.title else row.text).strip()
    words = title.split()
    evidence, score = [], 0.0

    if parsed:
        score += _NUMBERING_WEIGHT[parsed.kind]
        evidence.append(f"numbering:{parsed.kind}:{parsed.label}")

    letters = [char for char in title if char.isalpha()]
    upper_ratio = sum(char.isupper() for char in letters) / len(letters) if letters else 0
    no_terminal = not row.text.endswith(_TERMINAL_PUNCT)

    style = None
    if row.layout:
        layout = row.layout
        style = (round(layout.size * 2) / 2, layout.bold)
        ratio = layout.size / profile.body_size
        if ratio >= 1.7:
            score += 0.30
        elif ratio >= 1.35:
            score += 0.25
        elif ratio >= 1.15:
            score += 0.15
        if ratio >= 1.15:
            evidence.append(f"size_ratio:{ratio:.2f}")
        if layout.bold:
            score += 0.15
            evidence.append("bold")
        if layout.block_rows == 1 or (
            row.gap_above is not None and row.gap_above >= 1.3 * profile.line_gap
        ):
            score += 0.10
            evidence.append("isolated")
        if len(words) <= 10:
            score += 0.05
            evidence.append("short")

        # Table-like evidence: each is only a penalty, never a rejection.
        fragments = layout.fragments
        wide_gaps = sum(
            1 for a, b in zip(fragments, fragments[1:])
            if b.x0 - a.x1 > max(3 * profile.body_size, 25)
        )
        if len(fragments) >= 3 and wide_gaps >= 2:
            score -= 0.15
            evidence.append("table:separated_fragments")
        if row.aligned:
            score -= 0.20
            evidence.append("table:aligned_columns")
    else:
        # Text-only (OCR) evidence; no font information exists.
        if row.blank_before:
            score += 0.10
            evidence.append("isolated_line")
        if len(words) <= 6 and no_terminal:
            score += 0.10
            evidence.append("short")

    if len(letters) >= 4 and upper_ratio >= 0.9:
        score += 0.10
        evidence.append("all_caps")

    section_type = num.APPENDIX if parsed and parsed.kind == num.APPENDIX else classify_title(title)
    if section_type:
        score += 0.10
        evidence.append(f"vocabulary:{section_type}")

    if normalise_title(title) in toc_titles or normalise_title(row.text) in toc_titles:
        score += 0.25
        evidence.append("toc_match")

    if title[:1].islower():
        score -= 0.30
        evidence.append("starts_lowercase")
    if row.text.endswith(".") and len(words) >= 6:
        score -= 0.25
        evidence.append("sentence_punctuation")
    if len(words) > 16:
        score -= 0.35
        evidence.append("long_line")
    elif len(words) > 12:
        score -= 0.20
        evidence.append("long_line")

    visible = [char for char in title if not char.isspace()]
    if visible and sum(char.isdigit() or char in ".,%±+-–()" for char in visible) / len(visible) >= 0.4:
        score -= 0.25
        evidence.append("table:numeric")

    if row.merged:
        evidence.append("multi_line_heading")

    if row.layout is None:
        score = min(score, OCR_CONFIDENCE_CAP)
        evidence.append("ocr_text_only")

    return _Candidate(row, parsed, title, score, evidence, section_type, style)


# --- 6. Document consistency -------------------------------------------------------------


def _apply_document_consistency(candidates: list[_Candidate], rows: list[_Row]) -> None:
    long_rows_by_style = Counter(
        (round(row.layout.size * 2) / 2, row.layout.bold)
        for row in rows
        if row.layout and len(row.text.split()) > 12
    )

    for candidate in candidates:
        if candidate.style and not candidate.numbering and long_rows_by_style[candidate.style] >= 3:
            candidate.score -= 0.20
            candidate.evidence.append("style_used_for_paragraphs")

    groups = defaultdict(list)
    for candidate in candidates:
        if candidate.score >= MIN_CONFIDENCE:
            groups[(
                candidate.style,
                candidate.numbering.kind if candidate.numbering else None,
                candidate.numbering.depth if candidate.numbering else None,
            )].append(candidate)
    for group in groups.values():
        if len(group) >= 2:
            for candidate in group:
                candidate.score += 0.05
                candidate.evidence.append("consistent_style")

    # Decimal numbering: missing parents and out-of-sequence numbers lower
    # confidence but never block detection.
    seen, last_child = set(), {}
    for candidate in candidates:
        parsed = candidate.numbering
        if not parsed or parsed.kind != num.DECIMAL or candidate.score < MIN_CONFIDENCE:
            continue
        parts = [int(part) for part in parsed.label.split(".")]
        parent = tuple(parts[:-1])
        if parent and parent not in seen:
            candidate.score -= 0.05
            candidate.evidence.append("numbering:missing_parent")
        expected = last_child.get(parent, 0) + 1
        if parts[-1] != expected:
            candidate.score -= 0.05
            candidate.evidence.append("numbering:out_of_sequence")
        last_child[parent] = parts[-1]
        seen.add(tuple(parts))


def _apply_reference_region(candidates: list[_Candidate]) -> None:
    """Inside a references section, citation-like lines are not headings."""
    in_references = False

    for candidate in candidates:
        if candidate.score >= MIN_CONFIDENCE and candidate.section_type == "references":
            in_references = True
            continue
        if in_references and candidate.score >= MIN_CONFIDENCE and (
            candidate.section_type == "appendix"
            or (candidate.numbering and candidate.numbering.kind in (num.CHAPTER_WORD, num.APPENDIX))
        ):
            in_references = False
        if in_references and _REFERENCE_ENTRY.search(candidate.row.text):
            candidate.score -= 0.40
            candidate.evidence.append("reference_entry")


# --- 7. Bookmarks ----------------------------------------------------------------------


def _bookmarks_plausible(bookmarks: list[Bookmark], last_page: int) -> bool:
    if len(bookmarks) < 2:
        return False
    if any(not 1 <= b.page_number <= last_page for b in bookmarks):
        return False
    generic = sum(
        1 for b in bookmarks
        if re.fullmatch(r"(page|p\.?)\s*\d+|untitled|bookmark\s*\d*|\d+", b.title.strip(), re.IGNORECASE)
    )
    if generic >= 0.5 * len(bookmarks):
        return False
    if len({normalise_title(b.title) for b in bookmarks}) < 0.6 * len(bookmarks):
        return False
    ordered = sum(1 for a, b in zip(bookmarks, bookmarks[1:]) if b.page_number >= a.page_number)
    return ordered >= 0.8 * (len(bookmarks) - 1)


def _title_variants(text: str) -> set[str]:
    parsed = num.parse_numbering(text)
    variants = {normalise_title(text)}
    if parsed and parsed.title:
        variants.add(normalise_title(parsed.title))
    return variants - {""}


def _similarity(a: str, b: str) -> float:
    best = 0.0
    for x in _title_variants(a):
        for y in _title_variants(b):
            best = max(best, 1.0 if x == y else difflib.SequenceMatcher(None, x, y).ratio())
    return best


def _match_bookmark(bookmark: Bookmark, candidates_by_page: dict) -> _Candidate | None:
    best, best_score = None, 0.0
    for page in (bookmark.page_number, bookmark.page_number + 1):
        for candidate in candidates_by_page.get(page, []):
            if candidate.used_by_bookmark:
                continue
            similarity = _similarity(bookmark.title, candidate.row.text)
            if similarity > best_score:
                best, best_score = candidate, similarity
        if best_score >= 0.8:
            break
    return best if best_score >= 0.8 else None


# --- 8. Levels -----------------------------------------------------------------------------


def _numbered_level(parsed: num.Numbering, kinds: set[str]) -> int:
    if parsed.kind in (num.CHAPTER_WORD, num.APPENDIX):
        return 1
    if parsed.kind == num.ROMAN:
        return 2 if num.CHAPTER_WORD in kinds else 1
    if parsed.kind == num.DECIMAL:
        return parsed.depth
    return 2 if (num.ROMAN in kinds or num.CHAPTER_WORD in kinds) else 1


def _style_level(style, style_levels: dict, fallback_tiers: list) -> int:
    if style in style_levels:
        return style_levels[style]
    if style_levels:
        larger = {level for (size, _), level in style_levels.items() if size > style[0]}
        return len(larger) + 1 if larger else 1
    return fallback_tiers.index(style) + 1 if style in fallback_tiers else 1


def _assign_levels(candidates: list[_Candidate], style_levels_seed: dict) -> None:
    kinds = {c.numbering.kind for c in candidates if c.numbering}

    style_votes = defaultdict(Counter)
    for style, level in style_levels_seed.items():
        style_votes[style][level] += 3
    for candidate in candidates:
        if candidate.numbering:
            candidate.level = _numbered_level(candidate.numbering, kinds)
            if candidate.style:
                style_votes[candidate.style][candidate.level] += 1
    style_levels = {style: votes.most_common(1)[0][0] for style, votes in style_votes.items()}

    unmapped = sorted(
        {c.style for c in candidates if not c.numbering and c.style and c.style not in style_levels},
        key=lambda s: (-s[0], not s[1]),
    )
    for candidate in candidates:
        if candidate.level is None:
            candidate.level = (
                _style_level(candidate.style, style_levels, unmapped) if candidate.style else 1
            )
        candidate.level = max(1, min(candidate.level, 6))


# --- Assembly ------------------------------------------------------------------------------


def _draft_from_candidate(candidate: _Candidate, detection_source: str, score: float,
                          extra_evidence: list[str], level: int) -> SectionDraft:
    parsed = candidate.numbering
    return SectionDraft(
        level=level,
        title=(candidate.title or candidate.row.text)[:500],
        numbering=parsed.label if parsed else None,
        numbering_style=parsed.kind if parsed else None,
        start_page=candidate.row.page,
        start_offset=candidate.row.start,
        heading_text_source=candidate.row.source,
        detection_source=detection_source,
        confidence_score=score,
        offset_exact=True,
        evidence=extra_evidence + candidate.evidence,
        section_type=candidate.section_type,
        style_key=candidate.style,
    )


def detect_structure(pages: list[PageInput], bookmarks: list[Bookmark]) -> list[SectionDraft]:
    if not pages:
        return []

    texts = {page.page_number: page.text for page in pages}
    last_page = max(texts)

    rows = _collect_rows(pages)
    profile = _profile(rows, pages)
    _mark_noise(rows, profile)
    toc_titles = _detect_toc(rows)
    rows = _merge_multiline(rows, profile)
    _mark_aligned_rows(rows, profile)

    candidates = [
        _score(row, profile, toc_titles)
        for row in rows
        if not row.noise and row.start is not None
    ]
    _apply_document_consistency(candidates, rows)
    _apply_reference_region(candidates)

    drafts: list[SectionDraft] = []
    usable_bookmarks = bookmarks if _bookmarks_plausible(bookmarks, last_page) else []
    bookmark_style_levels = {}
    max_bookmark_level = 0

    if usable_bookmarks:
        by_page = defaultdict(list)
        for candidate in candidates:
            by_page[candidate.row.page].append(candidate)
        max_bookmark_level = max(b.level for b in usable_bookmarks)

        for bookmark in usable_bookmarks:
            match = _match_bookmark(bookmark, by_page)
            if match is not None:
                match.used_by_bookmark = True
                score = 0.75 + 0.25 * max(0.0, min(match.score, 1.0))
                drafts.append(_draft_from_candidate(
                    match, COMBINED, score,
                    ["bookmark_match", f"bookmark_level:{bookmark.level}"], bookmark.level,
                ))
                if match.style:
                    bookmark_style_levels[match.style] = bookmark.level
            else:
                parsed = num.parse_numbering(bookmark.title)
                drafts.append(SectionDraft(
                    level=bookmark.level,
                    title=((parsed.title if parsed and parsed.title else bookmark.title))[:500],
                    numbering=parsed.label if parsed else None,
                    numbering_style=parsed.kind if parsed else None,
                    start_page=bookmark.page_number,
                    start_offset=0,
                    heading_text_source=BOOKMARK,
                    detection_source=BOOKMARK_ONLY,
                    confidence_score=0.5,
                    offset_exact=False,
                    evidence=["bookmark_only", "heading_text_not_found",
                              f"bookmark_level:{bookmark.level}"],
                    section_type=classify_title(parsed.title if parsed and parsed.title else bookmark.title),
                ))

    remaining = [c for c in candidates if not c.used_by_bookmark]
    _assign_levels(remaining, bookmark_style_levels)

    for candidate in remaining:
        if usable_bookmarks and candidate.level <= max_bookmark_level:
            candidate.score -= 0.15
            candidate.evidence.append("not_in_bookmarks")
        if candidate.score < MIN_CONFIDENCE:
            continue
        drafts.append(_draft_from_candidate(
            candidate,
            NATIVE_LAYOUT if candidate.row.source == NATIVE else OCR_TEXT,
            candidate.score, [], candidate.level,
        ))

    for draft in drafts:
        draft.confidence_score = round(max(0.0, min(draft.confidence_score, 1.0)), 3)
        if draft.detection_source == OCR_TEXT:
            draft.confidence_score = min(draft.confidence_score, OCR_CONFIDENCE_CAP)

    # Keep one section per start position (the strongest one).
    drafts.sort(key=lambda d: (d.start_page, d.start_offset, -d.confidence_score))
    unique = []
    for draft in drafts:
        if unique and (unique[-1].start_page, unique[-1].start_offset) == (draft.start_page, draft.start_offset):
            continue
        unique.append(draft)
    drafts = [d for d in unique if d.confidence_score >= MIN_CONFIDENCE]

    # Boundaries; drop sections whose span has no text, then recompute.
    while True:
        assign_boundaries(drafts, texts, last_page)
        kept = [
            d for d in drafts
            if (d.start_page, d.start_offset) < (d.end_page, d.end_offset) and span_has_text(texts, d)
        ]
        if len(kept) == len(drafts):
            break
        drafts = kept

    stack: list[int] = []
    for index, draft in enumerate(drafts):
        while stack and drafts[stack[-1]].level >= draft.level:
            stack.pop()
        draft.parent_index = stack[-1] if stack else None
        draft.position = index + 1
        stack.append(index)

    validate_sections(drafts, texts)
    return drafts

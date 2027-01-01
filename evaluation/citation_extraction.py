"""Phase 5e.1 — offline citation extraction from exported Fortis responses.

Pure function :func:`extract_citations` takes one exported attempt's raw
response text and the public evidence IDs that were supplied for that
attempt, and returns an ordered list of :class:`CitationOccurrence` records
alongside the unique recognised IDs in first-appearance order.  No
inference, no ground truth, no network, no files are created on import.

Citation parsing rules
----------------------
* A **citation candidate** is any ``[ ... ]`` group (where ``...`` contains
  no nested brackets) that is not part of a markdown link, inline code, or
  fenced code block.  The inner content is split on commas into tokens;
  each token is trimmed and matched against the supplied IDs.

* **Exact matching first:** each trimmed token is checked for exact
  case-sensitive membership in the supplied ID set *before* any
  restrictive token-alphabet pattern is applied.  This means supplied IDs
  containing punctuation (e.g. ``log:42``) or non-ASCII characters
  (e.g. ``EV-001-é``) are recognised when they appear in brackets.

* **Distinguishing from ordinary bracketed prose, markdown links, and code
  examples:**

  - *Markdown links* ``[text](url)`` and *images* ``![alt](url)`` are
    excluded entirely, including the destination URL.  Bracketed groups
    inside the URL (e.g. ``[label](https://example.com/[EV-1])``) are
    never treated as citation candidates.

  - *Inline code* (backtick-delimited) and *fenced code blocks*
    (triple-backtick or triple-tilde) are excluded.  Bracketed groups
    inside code are not citation candidates.

  - *Ordinary bracketed prose* such as ``[note: see below]`` is not a
    citation candidate unless the exact text (after trimming) matches a
    supplied ID.  The rule is: if the trimmed content contains spaces
    and is not an exact supplied ID, it is prose and is not a candidate.
    A single word like ``[sic]`` (no spaces) is a candidate token and
    is classified as ``unknown`` (not silently ignored).

* **Malformed references** are flagged for manual review without credit:

  - Empty brackets ``[]`` or whitespace-only brackets ``[   ]``.
  - Trailing commas ``[EV-1,]`` or double commas ``[EV-1,,EV-2]``.
  - Unclosed brackets ``[EV-1`` (no closing ``]``).
  - Nested brackets ``[[EV-1]]`` (the inner group is inside an outer
    bracketed group).

  Malformed references are never credited.  Detection continues after a
  malformed reference so that later valid citations are still found.

* **Adjacent references** such as ``[SOC-001-E01][SOC-001-E02]`` are
  detected as two separate candidates because the regex matches each
  ``[ ... ]`` group independently.

* **Comma-separated groups** such as ``[EV-001, EV-002]`` are split on
  commas; each token is trimmed and matched individually.  The raw
  reference is the full bracketed group including the commas.

* **Ambiguous references** (a token that is a strict prefix of a supplied
  ID, or a supplied ID that is a strict prefix of the token)
  are flagged as ``ambiguous`` for manual review.  The reason string
  lists the colliding supplied IDs in sorted order for determinism.

* **Unknown references** (a well-formed token that does not exactly
  match any supplied ID and has no prefix collision) are classified as
  ``unknown``.  An unknown ID may belong to another case; it is not
  assumed to be fabricated.

* **Bare mentions** (an ID appearing in prose without brackets, e.g.
  "see SOC-001-E01 for details") are **not** citation candidates and
  are never credited.  Only bracketed references are considered.

* **Guessed ranges** are not expanded and never credited:

  - *En-dash ranges* ``[EV-001–EV-005]`` (U+2013) are not citation
    candidates at all.  The en-dash is not a comma separator, so the
    whole inner content is one token.  If it is not an exact supplied
    ID, it is treated as ordinary prose (a range expression) and
    produces no occurrence.

  - *Double-dot ranges* ``[EV-001..EV-005]`` are one token classified
    as ``unknown`` (not ambiguous, because the prefix check is applied
    to the full token, not to sub-strings).  Neither endpoint is
    credited.

* **Determinism:** the entire result (including reason strings) is
  deterministic.  Prefix-collision reasons list colliding IDs in sorted
  order.  The result does not depend on the order of supplied IDs or on
  ``PYTHONHASHSEED``.

Limitations
-----------
* This phase only checks whether an ID was supplied for the attempt.
  Whether a cited ID actually supports a finding is a separate decision
  for Phase 5e.2.
* Correctness, coverage, scoring integration, and reporting are left
  for later phases.
* The parser is deterministic and uses only the Python standard library.
* The response and the supplied IDs are never mutated.
* Code-fence detection is line-based: a fence starts at a line whose
  first non-whitespace characters are three or more backticks or tildes,
  and ends at the next line with the same fence character.  This is a
  heuristic for free-form model output and may not handle every edge
  case of markdown code fences.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Set
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple, Union

__all__ = [
    "CitationExtractionError",
    "CitationOccurrence",
    "CitationExtractionResult",
    "extract_citations",
]


class CitationExtractionError(ValueError):
    """Raised for any citation-extraction input validation failure."""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CitationOccurrence:
    """One citation occurrence in the response.

    ``raw`` is the exact bracketed text as it appears in the response
    (including the brackets and any internal whitespace).

    ``parsed_id`` is the recognised evidence ID if the occurrence is
    ``recognised``, or ``None`` otherwise.

    ``status`` is one of:

    * ``"recognised"`` — the token exactly matches a supplied ID.
    * ``"unknown"`` — the token is well-formed but does not match any
      supplied ID.  It may belong to another case.
    * ``"malformed"`` — the bracketed group is empty, contains only
      whitespace, or has unbalanced brackets.
    * ``"ambiguous"`` — the token is a strict prefix of a supplied ID,
      or a supplied ID is a strict prefix of the token.  Flagged for
      manual review to prevent silent partial-match credit.

    ``reason`` is a human-readable explanation of the classification.

    ``start`` / ``end`` are zero-based, end-exclusive character offsets
    into the original response.  ``response[start:end]`` reproduces
    ``raw`` exactly.
    """

    raw: str
    parsed_id: Optional[str]
    status: str
    reason: str
    start: int
    end: int


@dataclass(frozen=True)
class CitationExtractionResult:
    """Result of :func:`extract_citations`.

    ``occurrences`` is the ordered tuple of :class:`CitationOccurrence`
    records, one per bracketed citation candidate found in the response,
    in response order.  Repeated occurrences of the same ID are all
    preserved.

    ``recognised_ids`` is the tuple of unique recognised IDs in
    first-appearance order.  Only IDs with status ``"recognised"`` are
    included.
    """

    occurrences: Tuple[CitationOccurrence, ...]
    recognised_ids: Tuple[str, ...]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

# A bracketed group whose inner content contains no nested brackets.
_ANY_BRACKET_RE = re.compile(r"\[([^\[\]]*)\]")

# Markdown link: [text](url) — the full link including the destination.
# The URL may contain brackets (e.g. [EV-1]) which must be excluded.
_MD_LINK_RE = re.compile(r"\[[^\[\]]*\]\([^)]*\)")

# Markdown image: ![alt](url)
_MD_IMAGE_RE = re.compile(r"!\[[^\[\]]*\]\([^)]*\)")

# Inline code: `...` or ``...``
_INLINE_CODE_RE = re.compile(r"`[^`]+`")

# Fenced code block: ``` ... ``` or ~~~ ... ~~~
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")


def _validate_response(response: Any) -> Optional[str]:
    """Validate the response argument.  Returns the response string or None."""
    if response is None:
        return None
    if not isinstance(response, str):
        raise CitationExtractionError(
            f"response must be str or None, got {type(response).__name__}"
        )
    return response


def _validate_evidence_ids(evidence_ids: Any) -> List[str]:
    """Validate the evidence_ids argument.

    Accepts only lists and tuples of non-blank, non-duplicate strings.
    Rejects mappings, sets, frozensets, generators, strings, bytes,
    and None.  Returns a new list of trimmed IDs.
    """
    if evidence_ids is None:
        raise CitationExtractionError(
            "evidence_ids must be a sequence of strings, got None"
        )
    if isinstance(evidence_ids, (str, bytes, bytearray)):
        raise CitationExtractionError(
            f"evidence_ids must be a sequence of strings, got {type(evidence_ids).__name__}"
        )
    if isinstance(evidence_ids, (Mapping, Set, frozenset)):
        raise CitationExtractionError(
            f"evidence_ids must be a sequence of strings, got {type(evidence_ids).__name__}"
        )
    if not isinstance(evidence_ids, (list, tuple)):
        raise CitationExtractionError(
            f"evidence_ids must be a sequence of strings, got {type(evidence_ids).__name__}"
        )
    items = list(evidence_ids)

    seen: set[str] = set()
    out: List[str] = []
    for i, item in enumerate(items):
        if not isinstance(item, str):
            raise CitationExtractionError(
                f"evidence_ids[{i}] must be a string, got {type(item).__name__}"
            )
        trimmed = item.strip()
        if not trimmed:
            raise CitationExtractionError(
                f"evidence_ids[{i}] must be a non-blank string"
            )
        if trimmed in seen:
            raise CitationExtractionError(
                f"evidence_ids[{i}] is a duplicate: {trimmed!r}"
            )
        seen.add(trimmed)
        out.append(trimmed)
    return out


def _classify_token(
    token: str,
    supplied_ids: set[str],
) -> Tuple[str, Optional[str], str]:
    """Classify a single trimmed token against the supplied IDs.

    Returns (status, parsed_id, reason).
    """
    if token in supplied_ids:
        return "recognised", token, (
            f"token {token!r} exactly matches a supplied evidence ID"
        )

    if ".." in token:
        return "unknown", None, "unverified range, no expansion"

    # Check for prefix collision: token is a strict prefix of a supplied
    # ID, or a supplied ID is a strict prefix of the token.  Use sorted
    # order for deterministic reasons across processes.
    for sid in sorted(supplied_ids):
        if sid.startswith(token) or token.startswith(sid):
            return "ambiguous", None, (
                f"token {token!r} is a strict prefix of supplied ID "
                f"{sid!r} or vice versa; flagged for manual review"
            )

    return "unknown", None, (
        f"token {token!r} does not match any supplied evidence ID; "
        "it may belong to another case"
    )


def _find_citation_candidates(
    response: str,
    supplied_ids: set[str],
) -> List[CitationOccurrence]:
    """Find all citation candidates in the response.

    Returns a list of CitationOccurrence records in response order.
    """
    occurrences: List[CitationOccurrence] = []

    # Build a set of character offsets that are inside code regions
    # (inline code or fenced code blocks) and should be skipped.
    code_spans: List[Tuple[int, int]] = []
    for m in _INLINE_CODE_RE.finditer(response):
        code_spans.append((m.start(), m.end()))
    # Fenced code blocks: find pairs of fence lines.
    lines = response.split("\n")
    fence_open = -1
    fence_char = ""
    for i, line in enumerate(lines):
        fm = _FENCE_RE.match(line)
        if fm:
            if fence_open == -1:
                fence_open = i
                fence_char = fm.group(1)[0]
            elif line.strip().startswith(fence_char * 3):
                # Close the fence.
                start_offset = sum(len(l) + 1 for l in lines[:fence_open])
                end_offset = sum(len(l) + 1 for l in lines[:i + 1])
                code_spans.append((start_offset, end_offset))
                fence_open = -1
    if fence_open != -1:
        start_offset = sum(len(l) + 1 for l in lines[:fence_open])
        code_spans.append((start_offset, len(response)))

    def _in_code(pos: int) -> bool:
        return any(s <= pos < e for s, e in code_spans)

    # Build a set of offsets that are part of markdown links/images.
    # The full link including the destination URL is excluded.
    md_link_spans: List[Tuple[int, int]] = []
    for m in _MD_LINK_RE.finditer(response):
        md_link_spans.append((m.start(), m.end()))
    for m in _MD_IMAGE_RE.finditer(response):
        md_link_spans.append((m.start(), m.end()))

    def _in_md_link(pos: int) -> bool:
        return any(s <= pos < e for s, e in md_link_spans)

    # Track which positions are already consumed by a matched group
    # (closed, nested, or unclosed) to avoid double-counting.
    consumed: set[int] = set()

    def _consume(start: int, end: int) -> None:
        for i in range(start, end):
            consumed.add(i)

    # --- Pass 1: nested brackets [[EV-1]] ---
    # The outer [ is at position i, the inner [ is at i+1.
    # The inner group [EV-1] is matched by _ANY_BRACKET_RE at i+1.
    # We detect nesting by checking if the character before a matched
    # group's [ is another [.
    for m in _ANY_BRACKET_RE.finditer(response):
        start = m.start()
        if start > 0 and response[start - 1] == "[":
            # This is the inner group of a nested pair.
            # The outer group spans from start-1 to the matching ].
            # Find the closing ] of the outer group.
            outer_start = start - 1
            # The inner group ends at m.end(). The outer ] is right after.
            outer_end = m.end()
            if outer_end < len(response) and response[outer_end] == "]":
                outer_end += 1
            raw = response[outer_start:outer_end]
            if not _in_code(outer_start) and not _in_md_link(outer_start):
                occurrences.append(CitationOccurrence(
                    raw=raw,
                    parsed_id=None,
                    status="malformed",
                    reason="nested brackets; flagged for manual review",
                    start=outer_start,
                    end=outer_end,
                ))
                _consume(outer_start, outer_end)

    # --- Pass 2: closed bracket groups (non-nested) ---
    for m in _ANY_BRACKET_RE.finditer(response):
        start = m.start()
        end = m.end()
        raw = response[start:end]
        inner = m.group(1)

        # Skip if inside code.
        if _in_code(start):
            continue

        # Skip if part of a markdown link or image.
        if _in_md_link(start):
            continue

        # Skip if already consumed as part of a nested pair.
        if start in consumed:
            continue

        # Empty or whitespace-only brackets: malformed.
        if not inner.strip():
            occurrences.append(CitationOccurrence(
                raw=raw,
                parsed_id=None,
                status="malformed",
                reason="bracketed group is empty or contains only whitespace",
                start=start,
                end=end,
            ))
            _consume(start, end)
            continue

        stripped = inner.strip()

        # Check for trailing comma, double comma, or empty tokens.
        # Split into tokens and check for empty ones.
        tokens = [t.strip() for t in stripped.split(",")]
        if any(t == "" for t in tokens):
            occurrences.append(CitationOccurrence(
                raw=raw,
                parsed_id=None,
                status="malformed",
                reason="empty token in comma-separated group; flagged for manual review",
                start=start,
                end=end,
            ))
            _consume(start, end)
            continue

        # En-dash range: [EV-001–EV-005] — not a candidate at all.
        # The en-dash (U+2013) is not a comma separator, so the whole
        # inner content is one token.  If it contains an en-dash and
        # is not an exact supplied ID, it is ordinary prose (a range
        # expression) and is not a citation candidate.
        if "\u2013" in stripped and stripped not in supplied_ids:
            _consume(start, end)
            continue

        # Ordinary bracketed prose: if the trimmed content contains
        # spaces and is not an exact supplied ID, it is prose, not a
        # citation candidate.  This handles [note: see below], [sic],
        # etc.  But [sic] is a single word without spaces, so it IS
        # a candidate token (classified as unknown).
        # The rule: if the content has spaces and is not a supplied ID,
        # it is prose.  If it has no spaces, it is a candidate token.
        if any(t not in supplied_ids and any(c.isspace() for c in t) for t in tokens):
            _consume(start, end)
            continue

        # Classify the token(s).
        for token in tokens:
            status, parsed_id, reason = _classify_token(token, supplied_ids)
            occurrences.append(CitationOccurrence(
                raw=raw,
                parsed_id=parsed_id,
                status=status,
                reason=reason,
                start=start,
                end=end,
            ))
        _consume(start, end)

    # --- Pass 3: unclosed brackets ---
    # Find [ that is not consumed, not in code, not in a markdown link.
    for i, ch in enumerate(response):
        if ch != "[" or i in consumed or _in_code(i) or _in_md_link(i):
            continue
        # Check if this is the outer [ of a nested pair (already handled).
        if i + 1 < len(response) and response[i + 1] == "[":
            continue
        # Find the extent of the unclosed bracket: scan to the next ],
        # [, or newline, whichever comes first.  If we find another [
        # before the ], it's an unclosed group (malformed).  The raw
        # text is from i to j (exclusive).
        j = i + 1
        found_close = False
        while j < len(response) and response[j] != "\n":
            if response[j] == "]":
                found_close = True
                break
            if response[j] == "[":
                break
            j += 1
        if not found_close:
            # Unclosed: no ] before another [ or newline.
            while j > i + 1 and response[j - 1].isspace():
                j -= 1
            raw = response[i:j]
            occurrences.append(CitationOccurrence(
                raw=raw,
                parsed_id=None,
                status="malformed",
                reason="unclosed bracket; flagged for manual review",
                start=i,
                end=j,
            ))
            _consume(i, j)

    # Sort by start position (stable sort preserves insertion order for
    # same start).
    occurrences.sort(key=lambda o: o.start)
    return occurrences


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def extract_citations(
    response: Optional[str],
    evidence_ids: Sequence[str],
) -> CitationExtractionResult:
    """Extract citation references from an exported Fortis response.

    Parameters
    ----------
    response:
        The raw response text, or ``None``.  Treated as untrusted data;
        never mutated.
    evidence_ids:
        The public evidence IDs that were supplied for this attempt.
        Must be a sequence of non-blank, non-duplicate strings.  The
        sequence is never mutated.

    Returns
    -------
    CitationExtractionResult
        ``occurrences``: ordered tuple of :class:`CitationOccurrence`
        records, one per citation candidate token, in response order.
        ``recognised_ids``: tuple of unique recognised IDs in
        first-appearance order.

    Raises
    ------
    CitationExtractionError
        If any input fails validation.

    Notes
    -----
    * ``None`` or blank responses yield an empty result (no occurrences,
      no recognised IDs).
    * An empty ``evidence_ids`` sequence is valid: all well-formed
      bracketed tokens will be classified as ``unknown``.
    * The response and the supplied IDs are never mutated.
    * This phase only checks whether an ID was supplied.  Whether it
      supports a finding is a separate decision for Phase 5e.2.
    """
    resp = _validate_response(response)
    ids = _validate_evidence_ids(evidence_ids)
    supplied_set = set(ids)

    if resp is None or not resp.strip():
        return CitationExtractionResult(
            occurrences=(),
            recognised_ids=(),
        )

    occurrences = _find_citation_candidates(resp, supplied_set)

    # Build recognised_ids in first-appearance order.
    seen: set[str] = set()
    recognised: List[str] = []
    for occ in occurrences:
        if occ.status == "recognised" and occ.parsed_id is not None:
            if occ.parsed_id not in seen:
                seen.add(occ.parsed_id)
                recognised.append(occ.parsed_id)

    return CitationExtractionResult(
        occurrences=tuple(occurrences),
        recognised_ids=tuple(recognised),
    )

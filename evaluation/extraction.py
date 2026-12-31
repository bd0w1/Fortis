"""Phase 5d.2 — conservative offline claim extraction (stdlib only).

Pure function :func:`extract_claims` takes one exported attempt
(``case_id``, ``repetition``, ``success``, ``response``) and returns an
:class:`~evaluation.scoring.AttemptInput` alongside an ordered audit trail
(:class:`ExtractionResult`).  No inference, no ground truth, no aliases, no
network, no JSON loading, no files are created on import.

Extraction rules
----------------
* The raw response is treated as untrusted data and is never mutated.
* Text is segmented into units: markdown headings, list bullets, and
  sentences (split on ``.!?`` followed by whitespace or end of text).
  IP addresses, domains and dotted version numbers are never split.
* Each unit is classified by conservative, deterministic rules:
  - ``asserted``: a clear affirmative observation (e.g. "multiple failed
    logins were observed").  Negation markers (no, not, never, without,
    absence of, ...), advice markers (check, verify, should, may, might,
    could, consider, ...), question marks and quoted spans keep a unit
    out of ``asserted``.
  - ``unresolved``: negations, advice, questions, quotations, abstentions,
    compound statements that cannot be separated reliably, and any unit
    that does not fit a known pattern.  These are retained for the scorer
    to review; they are never silently discarded.
  - ``unsupported``: always empty.  Confirming a false claim requires
    separate evidence review, which happens at scoring time.
* Formatting (heading markers, bullet markers, surrounding whitespace) is
  removed without changing meaning.
* Deduplication uses the scorer's lowercase + whitespace normalisation
  within each attempt; the first occurrence's wording is retained and all
  occurrences are kept in the audit trail.
* A failed attempt (``success=False``) yields an ``AttemptInput`` with
  ``success=False`` and no claims, even if partial text exists.  This is
  distinct from a successful attempt with an empty/None response, which
  yields ``success=True`` and no claims.

Limitations
-----------
* Classification is rule-based and conservative: when in doubt, a unit is
  routed to ``unresolved`` for review rather than guessed.
* Quoted spans are detected by paired double quotes; nested or unbalanced
  quotes are treated as quotation context (unresolved).
* Compound statements joined by "and"/"but"/"or" that mix an observation
  with advice or a negation are flagged unresolved rather than split.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence, Tuple, Union

from evaluation.scoring import AttemptInput, ScoringError

__all__ = [
    "ExtractionError",
    "AuditEntry",
    "ExtractionResult",
    "extract_claims",
]


class ExtractionError(ValueError):
    """Raised for any extraction input validation failure."""


# ---------------------------------------------------------------------------
# Normalisation (same rule as the scorer: lowercase + collapse whitespace)
# ---------------------------------------------------------------------------


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ExtractionError(message)


def _check_case_id(case_id: Any, context: str) -> str:
    if not isinstance(case_id, str) or not case_id.strip():
        raise ExtractionError(f"{context}: case_id must be a non-blank string")
    return case_id


def _check_repetition(repetition: Any, context: str) -> int:
    if isinstance(repetition, bool) or not isinstance(repetition, int) or repetition <= 0:
        raise ExtractionError(
            f"{context}: repetition must be a positive int, got {repetition!r}"
        )
    return repetition


def _check_success(success: Any, context: str) -> bool:
    if not isinstance(success, bool):
        raise ExtractionError(f"{context}: success must be a bool, got {success!r}")
    return success


# ---------------------------------------------------------------------------
# Token / unit segmentation
# ---------------------------------------------------------------------------

# Dotted numeric tokens that must never be split: IP addresses, domains,
# version numbers (e.g. 192.168.1.1, example.com, v1.2.3, 10.0.0.42).
_DOTTED_TOKEN = r"(?:\d{1,3}\.){2,}\d{1,3}|[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)+|\bv?\d+(?:\.\d+)+\b"

# Sentence terminator: . ! ? followed by whitespace or end of text.
# The split occurs immediately after the terminator; the separating
# whitespace belongs to the next segment.
_SENTENCE_END = re.compile(r"(?<=[.!?])(?=\s|$)")

# Markdown heading: one or more '#' at line start.
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)

# Bullet: -, *, + or a numbered list marker at line start.
_BULLET = re.compile(r"^\s{0,3}(?:[-*+]|\d+[.)])\s+", re.MULTILINE)

# Quoted span: paired double quotes (straight or curly).
_QUOTE_OPEN = re.compile(r"[\"“]")
_QUOTE_CLOSE = re.compile(r"[\"”]")

# Negation markers (word-boundary, case-insensitive).  The contraction
# alternative (n't / n’t) is matched outside the whole-word group so it
# also fires inside words like "wasn't" and "wasn’t".
_NEGATION = re.compile(
    r"\b(?:no|not|never|none|neither|nor|without|absent|absence|lacking|lacks|lacked|did not|does not|do not|was not|were not|is not|are not|has not|have not|had not)\b|n['\u2019]t\b",
    re.IGNORECASE,
)

# Advice / uncertainty / question markers.
_ADVICE = re.compile(
    r"\b(?:check|verify|confirm|investigate|review|consider|recommend|should|shall|must|may|might|could|would|can|cannot|possible|possibly|perhaps|maybe|suggest|ensure|make sure|look for|watch for|examine|assess|determine|identify|test|run|execute|perform|try|attempt|avoid|prevent|mitigate|remediate|address|resolve|fix|update|patch|disable|enable|configure|set|apply|install|deploy|restart|reboot|isolate|block|quarantine)\b",
    re.IGNORECASE,
)

# Abstention markers.
_ABSTAIN = re.compile(
    r"\b(?:insufficient|inconclusive|unclear|unknown|cannot determine|unable to determine|no evidence|no data|not enough|lacking evidence|cannot confirm|unable to confirm|cannot verify|unable to verify|cannot establish|unable to establish|cannot rule out|unable to rule out|cannot say|unable to say|cannot tell|unable to tell|cannot conclude|unable to conclude|cannot assess|unable to assess|cannot evaluate|unable to evaluate|cannot judge|unable to judge|cannot establish|unable to establish|cannot ascertain|unable to ascertain|cannot establish|unable to establish|cannot establish|unable to establish)\b",
    re.IGNORECASE,
)

# Compound conjunctions that join clauses.
_COMPOUND = re.compile(r"\b(?:and|but|or|however|although|though|whereas)\b", re.IGNORECASE)

# Imperative / instruction verbs (first-person commands, not observations).
_IMPERATIVE = re.compile(
    r"^(?:reset|change|update|reboot|restart|disable|enable|configure|set|apply|install|deploy|isolate|block|quarantine|remove|delete|clear|flush|rotate|revoke|terminate|kill|stop|start|launch|open|close|lock|unlock|create|add|remove|modify|edit|write|send|forward|redirect|route|assign|allocate|provision|deprovision|migrate|sync|backup|restore|archive|purge|wipe|format|partition|mount|unmount|attach|detach|connect|disconnect|pair|unpair|register|deregister|subscribe|unsubscribe|enable|disable|activate|deactivate|suspend|resume|pause|unpause|throttle|unthrottle|rate.?limit|unlimit|cap|uncap|restrict|unrestrict|allow|deny|permit|forbid|prohibit|ban|unban|whitelist|blacklist|blocklist|allowlist|filter|unfilter|mask|unmask|encrypt|decrypt|hash|unhash|sign|verify|validate|invalidate|renew|expire|revoke|reissue|rekey|rotate|refresh|reload|rehash|recompute|recalculate|recompute|recompute)\b",
    re.IGNORECASE,
)

# Conditional / hypothetical markers.
_CONDITIONAL = re.compile(
    r"^(?:if|unless|until|when|whenever|wherever|whoever|whatever|whichever)\b",
    re.IGNORECASE,
)

# Section labels: "Findings", "Recommendations", "Summary", etc.
_SECTION_LABEL = re.compile(
    r"^(?:findings?|recommendations?|summary|conclusions?|observations?|notes?|details?|analysis|assessment|evaluation|results?|concerns?|actions?|next\s+steps?|appendix|references?|sources?)$",
    re.IGNORECASE,
)

# Evidence of a clear affirmative observation: a past-tense passive
# construction (was/were/had been + past participle) or a present
# perfect (has/have + past participle).  The participle must end in a
# recognisable past-participle suffix (ed) so that plain nouns and
# adjectives after "was"/"were" (e.g. "This was background
# information.", "The system was secure.", "The risk was high.",
# "The status was green.") do not qualify.  Irregular participles
# that lack a regular suffix (including those ending in "en" or "wn",
# e.g. "taken", "stolen", "written") are matched via a small closed
# set.  A unit is only asserted when this evidence is present;
# unfamiliar background prose without it is routed to review.
_AFFIRMATIVE_EVIDENCE = re.compile(
    r"\b(?:was|were|had been|has|have)\s+\w+ed\b",
    re.IGNORECASE,
)

# Common adjectives that end in "ed" but are not past participles.
# Excluded from affirmative evidence so that "The status was red."
# is not mistaken for an event.
_ED_ADJECTIVES = frozenset({
    "red", "dead", "mad", "sad", "bad", "glad", "aged", "doomed", "jaded",
})

# Irregular past participles that do not end in a regular suffix.
# Checked as a fallback when _AFFIRMATIVE_EVIDENCE does not match.
_IRREGULAR_PARTICIPLES = frozenset({
    "reset", "taken", "shown", "given", "broken", "chosen", "driven",
    "drunk", "eaten", "fallen", "flown", "forgotten", "fought", "found",
    "frozen", "grown", "hidden", "held", "hit", "hung", "kept", "knelt",
    "known", "laid", "led", "lent", "lost", "made", "meant", "met",
    "paid", "put", "read", "ridden", "risen", "run", "said", "seen",
    "sent", "set", "shaken", "shot", "slept", "sold", "spent", "spoken",
    "stolen", "stood", "struck", "sworn", "torn", "thrown", "told",
    "worn", "written", "beaten", "bent", "bitten", "bled", "blown",
    "brought", "built", "burnt", "burst", "caught", "come", "cost",
    "cut", "dug", "done", "drawn", "fed", "felt", "fled", "gotten",
    "ground", "heard", "hewn", "let", "lit", "proved", "slain", "slit",
    "smitten", "sown", "sprung", "spun", "strung", "swum", "swept",
    "swollen", "trod", "woven",
})

# Matches "was/were/had been/has/have + <word>" so the fallback can
# check the word against _IRREGULAR_PARTICIPLES.
_PARTICIPLE_CONTEXT = re.compile(
    r"\b(?:was|were|had been|has|have)\s+(\w+)\b",
    re.IGNORECASE,
)


def _strip_formatting(text: str) -> str:
    """Remove heading markers, bullet markers, and collapse whitespace.

    Does not alter words, punctuation, or meaning.
    """
    text = _HEADING.sub("", text)
    text = _BULLET.sub("", text)
    return " ".join(text.split())


def _segment(text: str) -> list[tuple[int, int, str]]:
    """Split *text* into (start, end, raw_unit) segments.

    Segments are:
    * markdown headings (line with leading #)
    * list bullets (line with leading -, *, +, or numbered marker)
    * sentences within prose (split on .!? followed by whitespace)

    Offsets are character offsets into the original *text*.
    Dotted tokens (IPs, domains, versions) are never split.
    """
    segments: list[tuple[int, int, str]] = []

    # Find all heading and bullet line starts.
    line_starts: list[int] = []
    for m in _HEADING.finditer(text):
        line_starts.append(m.start())
    for m in _BULLET.finditer(text):
        line_starts.append(m.start())
    line_starts = sorted(set(line_starts))

    # Build a list of "blocks": each block is either a heading/bullet line
    # or a prose span between such lines.
    blocks: list[tuple[int, int]] = []
    prev_end = 0
    for ls in line_starts:
        if ls > prev_end:
            blocks.append((prev_end, ls))
        # Find the end of this line (newline or end of text).
        nl = text.find("\n", ls)
        if nl == -1:
            nl = len(text)
        blocks.append((ls, nl))
        prev_end = nl + 1
    if prev_end < len(text):
        blocks.append((prev_end, len(text)))

    for start, end in blocks:
        raw = text[start:end]
        stripped = raw.strip()
        if not stripped:
            continue
        # Determine if this block is a heading or bullet.
        is_structural = bool(
            _HEADING.match(raw) or _BULLET.match(raw)
        )
        if is_structural:
            segments.append((start, end, raw))
        else:
            # Split prose into sentences.
            pos = 0
            for m in _SENTENCE_END.finditer(raw):
                sent_end = m.start()  # terminator already matched; keep exact offsets
                seg_raw = raw[pos:sent_end]
                if seg_raw.strip():
                    segments.append((start + pos, start + sent_end, seg_raw))
                pos = sent_end
            tail = raw[pos:]
            if tail.strip():
                segments.append((start + pos, end, tail))

    return segments


def _has_quote(text: str) -> bool:
    """True if the text contains a paired or unpaired double-quote span."""
    return bool(_QUOTE_OPEN.search(text))


def _clean_claim(text: str) -> str:
    """Remove sentence-ending punctuation from *text* where safe.

    Strips trailing ``.!?`` and surrounding whitespace.  Internal
    punctuation is preserved.  The result is used for deduplication and
    as the claim text passed to the scorer; the original audit text is
    unchanged.
    """
    return text.rstrip().rstrip(".!?").rstrip()


def _capitalize_first(text: str) -> str:
    """Capitalise the first alphabetic character, leaving the rest unchanged."""
    for i, ch in enumerate(text):
        if ch.isalpha():
            return text[:i] + ch.upper() + text[i + 1:]
    return text


def _has_affirmative_evidence(text: str) -> bool:
    """Return True if *text* contains a clear affirmative observation.

    Checks for a past-tense passive or present-perfect construction
    followed by a recognisable past participle (regular suffix or
    irregular form).  Adjectives and plain nouns after "was"/"were"
    do not qualify.
    """
    for m in _PARTICIPLE_CONTEXT.finditer(text):
        word = m.group(1).lower()
        if word in _ED_ADJECTIVES:
            continue
        if word.endswith("ed"):
            return True
        if word in _IRREGULAR_PARTICIPLES:
            return True
    return False


def _classify_unit(unit: str) -> tuple[str, str]:
    """Classify one stripped unit.

    Returns (classification, reason) where classification is one of
    ``asserted``, ``unresolved``, ``unsupported``.

    A unit is ``asserted`` only when it is a clear affirmative
    observation.  Everything else — negations, advice, questions,
    quotations, abstentions, imperatives, conditionals, compound
    statements, and unfamiliar prose — is routed to ``unresolved`` for
    review.
    """
    norm = _normalize(unit)
    if not norm:
        return "unresolved", "blank unit"

    # Quoted text: never an asserted claim.
    if _has_quote(unit):
        return "unresolved", "contains quoted text; not treated as an asserted observation"

    # Question: never an asserted claim.
    if "?" in unit:
        return "unresolved", "question; not an asserted observation"

    # Negation: never an asserted claim.
    if _NEGATION.search(unit):
        return "unresolved", "negation; not an asserted observation"

    # Advice / uncertainty: never an asserted claim.
    if _ADVICE.search(unit):
        return "unresolved", "advice or uncertainty marker; not an asserted observation"

    # Abstention: never an asserted claim.
    if _ABSTAIN.search(unit):
        return "unresolved", "abstention; not an asserted observation"

    # Imperative / instruction: never an asserted claim.
    if _IMPERATIVE.search(unit):
        return "unresolved", "imperative or instruction; not an asserted observation"

    # Conditional / hypothetical: never an asserted claim.
    if _CONDITIONAL.search(unit):
        return "unresolved", "conditional or hypothetical; not an asserted observation"

    # Section label: never an asserted claim.
    if _SECTION_LABEL.match(unit):
        return "unresolved", "section label; not an asserted observation"

    # Compound statement: split only when every clause independently
    # describes a clear affirmative observation.  A conjunction may join
    # observations with advice, negations, or instructions, and a single
    # "or"/"and" may express one ambiguous finding (e.g. "malware or
    # phishing was detected", "DNS and HTTP traffic were observed").
    # In those cases the whole unit is routed to review.
    if _COMPOUND.search(unit):
        clauses = _split_compound(unit)
        if clauses is not None:
            return "asserted", "compound of clear affirmative observations; split into clauses"
        return "unresolved", "compound statement; not split blindly, flagged for review"

    # Clear affirmative observation: no negation, no advice, no question,
    # no quote, no abstention, no imperative, no conditional, no compound,
    # and positive evidence of an affirmative construction.
    if _has_affirmative_evidence(unit):
        return "asserted", "clear affirmative observation without negation, advice, question, or quotation"

    # Unfamiliar prose without affirmative evidence is routed to review
    # rather than guessed.
    return "unresolved", "no clear affirmative observation evidence; routed to review"


def _split_compound(unit: str) -> list[tuple[int, int, str]] | None:
    """Split a compound unit into clause spans, or ``None`` if it must not be split.

    Returns a list of ``(start, end, clause_text)`` tuples where offsets
    are relative to *unit*.  Splitting happens only when every clause
    independently describes a clear affirmative observation (no negation,
    advice, question, quote, abstention, imperative, conditional, or
    section label, and positive affirmative evidence).  Otherwise the
    whole unit stays unresolved.

    Offsets are calculated from separator match positions and a forward
    cursor, so repeated clauses and irregular spacing are handled
    correctly without reusing offsets or truncating words.
    """
    # Never split on "or" — alternatives are ambiguous.
    if re.search(r"\bor\b", unit, re.IGNORECASE):
        return None

    # Find all "and" conjunctions and their positions.
    and_matches = list(re.finditer(r"\s+and\s+", unit, flags=re.IGNORECASE))
    if not and_matches:
        return None

    # Build clause spans using a forward cursor over separator positions.
    spans: list[tuple[int, int]] = []
    cursor = 0
    for m in and_matches:
        raw = unit[cursor:m.start()]
        stripped = raw.strip()
        if not stripped:
            return None
        offset = raw.index(stripped)
        spans.append((cursor + offset, cursor + offset + len(stripped)))
        cursor = m.end()
    # Last clause after the final "and".
    raw = unit[cursor:]
    stripped = raw.strip()
    if not stripped:
        return None
    offset = raw.index(stripped)
    spans.append((cursor + offset, cursor + offset + len(stripped)))

    if len(spans) < 2:
        return None

    # Every clause must pass the safety checks (no negation, advice,
    # uncertainty, imperative, conditional, section label, or nested
    # compound) AND must contain a finite verb (was/were/had been/has/
    # have) so that shared-subject compounds like "DNS and HTTP traffic
    # were observed" are not split into fragments.  At least one clause
    # must have affirmative evidence; clauses without it are classified
    # independently by the caller.
    any_affirmative = False
    for start, end in spans:
        clause = unit[start:end]
        if (
            _has_quote(clause)
            or "?" in clause
            or _NEGATION.search(clause)
            or _ADVICE.search(clause)
            or _ABSTAIN.search(clause)
            or _IMPERATIVE.search(clause)
            or _CONDITIONAL.search(clause)
            or _SECTION_LABEL.match(clause)
            or _COMPOUND.search(clause)
            or not _PARTICIPLE_CONTEXT.search(clause)
        ):
            return None
        if _has_affirmative_evidence(clause):
            any_affirmative = True

    if not any_affirmative:
        return None

    return [(s, e, unit[s:e]) for s, e in spans]


def _split_compound_raw(raw: str) -> list[tuple[int, int, str]] | None:
    """Split a raw compound segment into clause spans.

    Works directly on the raw text (formatting markers and spacing
    preserved).  Returns ``(start, end, clause_text)`` tuples with
    offsets into *raw*, or ``None`` if the compound must not be split.
    """
    # Never split on "or" — alternatives are ambiguous.
    if re.search(r"\bor\b", raw, re.IGNORECASE):
        return None

    # Find all "and" conjunctions (surrounded by whitespace) in the raw text.
    and_matches = list(re.finditer(r"\s+and\s+", raw, flags=re.IGNORECASE))
    if not and_matches:
        return None

    # Build clause spans using a forward cursor over separator positions.
    spans: list[tuple[int, int]] = []
    cursor = 0
    for m in and_matches:
        raw_seg = raw[cursor:m.start()]
        stripped = raw_seg.strip()
        if not stripped:
            return None
        offset = raw_seg.index(stripped)
        spans.append((cursor + offset, cursor + offset + len(stripped)))
        cursor = m.end()
    # Last clause after the final "and".
    raw_seg = raw[cursor:]
    stripped = raw_seg.strip()
    if not stripped:
        return None
    offset = raw_seg.index(stripped)
    spans.append((cursor + offset, cursor + offset + len(stripped)))

    if len(spans) < 2:
        return None

    # Every clause must pass the safety checks (no negation, advice,
    # uncertainty, imperative, conditional, section label, or nested
    # compound) AND must contain a finite verb (was/were/had been/has/
    # have) so that shared-subject compounds like "DNS and HTTP traffic
    # were observed" are not split into fragments.  At least one clause
    # must have affirmative evidence; clauses without it are classified
    # independently by the caller.
    any_affirmative = False
    for s, e in spans:
        clause = raw[s:e]
        if (
            _has_quote(clause)
            or "?" in clause
            or _NEGATION.search(clause)
            or _ADVICE.search(clause)
            or _ABSTAIN.search(clause)
            or _IMPERATIVE.search(clause)
            or _CONDITIONAL.search(clause)
            or _SECTION_LABEL.match(clause)
            or _COMPOUND.search(clause)
            or not _PARTICIPLE_CONTEXT.search(clause)
        ):
            return None
        if _has_affirmative_evidence(clause):
            any_affirmative = True

    if not any_affirmative:
        return None

    return [(s, e, raw[s:e]) for s, e in spans]


# ---------------------------------------------------------------------------
# Audit entry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditEntry:
    """One decision in the extraction audit trail.

    ``start`` / ``end`` are character offsets into the original response
    text (0-based, end-exclusive).  ``text`` is the raw unit as it appears
    in the response (formatting markers included).  ``classification`` is
    one of ``asserted``, ``unresolved``, ``unsupported``, ``skipped``.
    ``reason`` explains the decision.
    """

    start: int
    end: int
    text: str
    classification: str
    reason: str


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtractionResult:
    """Result of :func:`extract_claims`.

    ``attempt`` is the :class:`~evaluation.scoring.AttemptInput` ready for
    :func:`~evaluation.scoring.score_attempt`.  ``audit`` is the ordered
    list of :class:`AuditEntry` records, one per decision.
    """

    attempt: AttemptInput
    audit: tuple[AuditEntry, ...] = field(default=(), compare=False)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def extract_claims(
    case_id: str,
    repetition: int,
    success: bool,
    response: str | None,
) -> ExtractionResult:
    """Extract claims from one exported attempt.

    Parameters
    ----------
    case_id:
        Non-blank case identifier.
    repetition:
        Positive integer repetition number.
    success:
        Whether the attempt succeeded.
    response:
        The raw response text, or ``None``.  Treated as untrusted data;
        never mutated.

    Returns
    -------
    ExtractionResult
        ``attempt``: an :class:`AttemptInput` with claims classified into
        ``asserted`` / ``unsupported`` / ``unresolved``.
        ``audit``: an ordered tuple of :class:`AuditEntry` records.

    Raises
    ------
    ExtractionError
        If any input fails validation.

    Notes
    -----
    * Failed attempts (``success=False``) yield no claims, even if
      partial text exists.
    * Successful attempts with ``None`` or blank responses yield no
      claims but ``success=True``.
    * ``unsupported`` is always empty; confirming a false claim requires
      separate evidence review at scoring time.
    * Deduplication uses lowercase + whitespace normalisation within the
      attempt; first occurrence's wording is retained.
    """
    _check_case_id(case_id, "extraction")
    _check_repetition(repetition, "extraction")
    _check_success(success, "extraction")

    # Validate response type (str or None).
    if response is not None and not isinstance(response, str):
        raise ExtractionError(
            f"extraction: response must be str or None, got {type(response).__name__}"
        )

    # Failed attempt: no predictions, regardless of response content.
    if not success:
        audit: list[AuditEntry] = []
        if response is not None and response.strip():
            audit.append(
                AuditEntry(
                    start=0,
                    end=len(response),
                    text=response,
                    classification="skipped",
                    reason="failed attempt: no predictions extracted",
                )
            )
        else:
            audit.append(
                AuditEntry(
                    start=0,
                    end=0,
                    text="",
                    classification="skipped",
                    reason="failed attempt: no response text",
                )
            )
        attempt = AttemptInput(
            case_id=case_id,
            repetition=repetition,
            success=False,
            asserted=(),
            unsupported=(),
            unresolved=(),
        )
        return ExtractionResult(attempt=attempt, audit=tuple(audit))

    # Successful attempt with None or blank response.
    if response is None or not response.strip():
        audit = [
            AuditEntry(
                start=0,
                end=0,
                text="",
                classification="skipped",
                reason="successful attempt: no response text",
            )
        ]
        attempt = AttemptInput(
            case_id=case_id,
            repetition=repetition,
            success=True,
            asserted=(),
            unsupported=(),
            unresolved=(),
        )
        return ExtractionResult(attempt=attempt, audit=tuple(audit))

    # Segment and classify.
    segments = _segment(response)
    audit = []
    asserted: list[str] = []
    unresolved: list[str] = []
    seen_asserted: set[str] = set()
    seen_unresolved: set[str] = set()

    for start, end, raw in segments:
        stripped = _strip_formatting(raw)
        if not stripped:
            audit.append(
                AuditEntry(
                    start=start,
                    end=end,
                    text=raw,
                    classification="skipped",
                    reason="blank unit after formatting removal",
                )
            )
            continue

        classification, reason = _classify_unit(stripped)

        # Section labels are retained in the audit trail only; they are
        # excluded from all claim tuples.
        if _SECTION_LABEL.match(stripped):
            audit.append(
                AuditEntry(
                    start=start,
                    end=end,
                    text=raw,
                    classification=classification,
                    reason=reason,
                )
            )
            continue

        if _COMPOUND.search(stripped):
            # A compound statement: try to split into clauses.  Each
            # clause is classified independently — asserted when it has
            # affirmative evidence, unresolved otherwise.
            clauses = _split_compound_raw(raw)
            if clauses is None:
                # Cannot split safely; keep the whole unit unresolved.
                audit.append(
                    AuditEntry(
                        start=start,
                        end=end,
                        text=raw,
                        classification="unresolved",
                        reason="compound statement; not split blindly, flagged for review",
                    )
                )
                claim = _clean_claim(stripped)
                norm = _normalize(claim)
                if norm not in seen_unresolved:
                    seen_unresolved.add(norm)
                    unresolved.append(claim)
            else:
                first_asserted = True
                for c_start, c_end, clause in clauses:
                    # Skip a bullet or heading prefix so the audit text
                    # starts at the first content character.
                    prefix = _BULLET.match(raw, c_start) or _HEADING.match(raw, c_start)
                    if prefix:
                        c_start = prefix.end()
                    abs_start = start + c_start
                    abs_end = start + c_end
                    # Strip trailing sentence-ending punctuation from the
                    # final clause's audit text (the full stop belongs to
                    # the sentence, not the observation).
                    audit_text = raw[c_start:c_end]
                    if c_end == len(raw):
                        audit_text = audit_text.rstrip(".!?")
                        abs_end = abs_start + len(audit_text)
                    # Classify this clause independently.
                    clause_stripped = _strip_formatting(clause)
                    clause_class, clause_reason = _classify_unit(clause_stripped)
                    audit.append(
                        AuditEntry(
                            start=abs_start,
                            end=abs_end,
                            text=audit_text,
                            classification=clause_class,
                            reason=clause_reason,
                        )
                    )
                    claim = _clean_claim(clause_stripped)
                    if clause_class == "asserted" and first_asserted:
                        claim = _capitalize_first(claim)
                        first_asserted = False
                    norm = _normalize(claim)
                    if clause_class == "asserted":
                        if norm not in seen_asserted:
                            seen_asserted.add(norm)
                            asserted.append(claim)
                    else:
                        if norm not in seen_unresolved:
                            seen_unresolved.add(norm)
                            unresolved.append(claim)
        else:
            audit.append(
                AuditEntry(
                    start=start,
                    end=end,
                    text=raw,
                    classification=classification,
                    reason=reason,
                )
            )
            if classification == "asserted":
                claim = _clean_claim(stripped)
                norm = _normalize(claim)
                if norm not in seen_asserted:
                    seen_asserted.add(norm)
                    asserted.append(claim)
            elif classification == "unresolved":
                claim = _clean_claim(stripped)
                norm = _normalize(claim)
                if norm not in seen_unresolved:
                    seen_unresolved.add(norm)
                    unresolved.append(claim)
        # "unsupported" is never produced by _classify_unit; it is reserved
        # for evidence-based confirmation at scoring time.

    attempt = AttemptInput(
        case_id=case_id,
        repetition=repetition,
        success=True,
        asserted=tuple(asserted),
        unsupported=(),
        unresolved=tuple(unresolved),
    )
    return ExtractionResult(attempt=attempt, audit=tuple(audit))

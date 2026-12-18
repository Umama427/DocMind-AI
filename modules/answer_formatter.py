"""Presentation-only formatting of verified, cited RAG evidence."""
import re

CITATION = re.compile(r'\[S\d+\]')


def format_answer(answer, status='answered'):
    """Preserve evidence verbatim; never format rejected or partial answers."""
    if status != 'answered' or not isinstance(answer, str):
        return answer
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    if not lines or any(not CITATION.search(line) or line.startswith(('#', '**', '- ', '>')) for line in lines):
        return answer
    unique = list(dict.fromkeys(lines))
    if len(unique) == 1:
        return unique[0]
    return '\n'.join('- ' + line for line in unique)


# Focus only narrowly requested obligations. Broad questions, yes/no questions,
# cross-row references and ambiguous evidence retain the original presentation.
_ROW = re.compile(r"^(?:[•▪]\s*|-\s*)?([^|\n]{3,100})\s*\|\s*(.+?)\s*(\[S\d+\])$")
_NARROW = re.compile(
    r"^(?:what\s+(?:additional|required|mandatory|deficiency)\s+"
    r"(courses?|training|documents?|certificates?|modules?|steps?|forms?)\b"
    r"|when\s+(?:must|do|should|are)\b.*?\b"
    r"(courses?|training|documents?|certificates?|modules?|steps?|forms?)\b)",
    re.I,
)
_OBLIGATION = re.compile(r"\b(?:must|shall|have to|has to|will have to|are required to|is required to|need to|needs to)\b", re.I)
_TIMING = re.compile(r"\b(?:within|during|before|after|by|in\s+(?:the\s+)?(?:first|last|next|\d+))\b", re.I)
_UNSAFE = re.compile(
    r"\b(?:except|unless|however|otherwise|waiv\w*|exempt\w*|subject to|"
    r"provided that|notwithstanding|only if|depending on|instead|alternatively|"
    r"see (?:section|page|above|below)|as (?:stated|described|specified) (?:above|below))\b", re.I
)
_REFERENCE = re.compile(r"^(?:they|it|these|those|such|this|the same|also|in addition)\b", re.I)
_STOP = {"a", "an", "the", "if", "who", "that", "at", "in", "for", "to", "of", "have", "has",
         "had", "been", "be", "are", "is", "students", "student", "applicants", "applicant",
         "employees", "employee", "they", "must", "do", "did", "should", "complete", "completed"}


def _normalized(text):
    return " ".join(text.split()).casefold()


def _mentions(text, label):
    return bool(re.search(r"(?<!\w)" + re.escape(_normalized(label)) + r"(?!\w)", _normalized(text)))


def _words(text):
    return set(re.findall(r"[a-z0-9]+", text.casefold())) - _STOP


def focus_answer(answer, question, sources, status="answered"):
    """Return a shorter, source-exact extract or None; never invent answer text.

    This is a display-only heuristic, not an additional semantic verification.
    All original backend evidence and citations must remain available to the user.
    """
    if status != "answered" or not isinstance(answer, str) or not isinstance(question, str):
        return None
    match = _NARROW.search(question.strip())
    if not match or re.search(r"\b(?:and\s+(?:what|when|how|whether|why)|compare|versus|vs\.?|or\s+what)\b", question, re.I):
        return None
    if _UNSAFE.search(question):
        return None
    noun = next(group for group in match.groups() if group)
    noun_pattern = re.compile(r"\b" + re.escape(noun.rstrip("s")) + r"s?\b", re.I)
    if not isinstance(sources, (list, tuple)):
        return None
    source_map = {}
    for source in sources:
        if not isinstance(source, dict) or not isinstance(source.get("text"), str):
            return None
        sid = source.get("source_id")
        if not isinstance(sid, str) or sid in source_map:
            return None
        source_map[sid] = source["text"]

    rows = []
    for line in answer.splitlines():
        if not line.strip():
            continue
        row = _ROW.fullmatch(line.strip())
        if not row or len(CITATION.findall(line)) != 1:
            return None
        label, body, citation = row.groups()
        label = label.strip()
        if not label or "|" in body or _UNSAFE.search(body):
            return None
        # Verify that the entire original row is present in its cited passage.
        # Ignore only whitespace and a decorative leading bullet.
        original_row = line.strip()[:-len(citation)].strip().lstrip("•▪- ").strip()
        source_text = source_map.get(citation[1:-1], "")
        if _normalized(original_row) not in _normalized(source_text):
            return None
        rows.append((label, body, citation))

    if not rows:
        return None
    matching = [row for row in rows if _mentions(question, row[0])]
    # Same-label continuation/conflict, multiple named subjects or missing label:
    # leave everything unchanged. All non-table material also falls back.
    if len(matching) != 1:
        return None
    label, body, citation = matching[0]
    if any(other != label and (_mentions(other, label) or _mentions(label, other)
                               or _mentions(body, other) or _mentions(other_body, label))
           for other, other_body, _ in rows):
        return None
    # Sentence boundaries: never split decimals or numbered list markers.
    sentences = re.split(r"(?<!\d)(?<!\b[A-Za-z])(?<=\.)\s+(?=[A-Z])", body)
    # The conservative extractor uses only an explicit, self-contained final
    # obligation. If earlier sentences discuss the same requirement, keep them.
    if len(sentences) < 2:
        return None
    earlier, last = " ".join(sentences[:-1]), sentences[-1].strip()
    if (noun_pattern.search(earlier) or _REFERENCE.search(last) or not last.endswith(".")
            or re.search(r"\b(?:not|never|no longer|prohibited|forbidden)\b", earlier, re.I)
            or re.search(r"\b(?:these|those|such|aforementioned|the above|the following|as applicable)\b", last, re.I)):
        return None
    if not noun_pattern.search(last) or not _OBLIGATION.search(last):
        return None
    if question.strip().lower().startswith("when ") and not _TIMING.search(last):
        return None
    # Preserve explicit population/condition qualifiers in the request.
    # Hyphenated population labels (e.g. part-time) must appear in the extract.
    for term in re.findall(r"\b[\w]+-[\w]+\b", question):
        if not _mentions(label, term) and not _mentions(last, term):
            return None
    condition = re.search(r"\bif\s+(.+?)[?!.]*$", question, re.I)
    if condition and not _words(condition.group(1)).issubset(_words(last)):
        return None
    # No unrecognized requested terms may be discarded. The query prefix is
    # intentionally small; compare remaining meaningful terms to the row label
    # and selected sentence, not to the omitted material.
    q_words = _words(question) - {
        "what", "when", "additional", "required", "mandatory", "deficiency",
        "which", "need", "needs", "these", "those", "such", "courses", "course",
        "training", "documents", "document", "certificates", "certificate",
        "modules", "module", "steps", "step", "forms", "form", "take", "submit",
        "pass", "finish",
    }
    if not q_words.issubset(_words(label + " " + last)):
        return None
    focused = f"{label} | {last} {citation}"
    if len(focused.split()) >= len(answer.split()):
        return None
    return focused

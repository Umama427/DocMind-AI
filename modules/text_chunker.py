
import re
import unicodedata


# ==========================================
# TEXT CLEANING
# ==========================================

def clean_text(text):
    """
    Clean extracted PDF text.
    """

    if not text:
        return ""

    text = unicodedata.normalize("NFC", text)

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = text.replace("\x00", "")

    text = re.sub(r"[ \t]+", " ", text)

    text = re.sub(r" *\n *", "\n", text)

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ==========================================
# TEXT CHUNKING
# ==========================================

def split_text(
    text,
    chunk_size=120,
    chunk_overlap=20
):
    """
    Divide text into overlapping word chunks.
    """

    if chunk_size <= 0:
        raise ValueError(
            "Chunk size must be positive."
        )

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    text = clean_text(text)

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = min(
            start + chunk_size,
            len(words)
        )

        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        if end == len(words):
            break

        start = end - chunk_overlap

    return chunks


# ==========================================
# DOCUMENT CHUNKING WITH METADATA
# ==========================================

def _table_row_chunks(cells, chunk_size, chunk_overlap):
    """Keep cells from the same row together, repeating its first-cell context.

    Explicit bullet lists in a two-column label cell share the same right-hand
    cell. Separate those labels for retrieval, never combine different rows.
    """
    if not cells or len(cells) < 2:
        return split_text(" ".join(cells or []), chunk_size, chunk_overlap)
    first = cells[0].strip()
    # Table extraction normalizes whitespace, but the bullet delimiters survive.
    labels = [first]
    if len(cells) == 2 and first.startswith(("•", "▪", "●")):
        items = [part.strip() for part in re.split(r"[•▪●]", first) if part.strip()]
        if len(items) > 1:
            labels = items
    rest = " | ".join(cells[1:]).strip()
    result = []
    for label in labels:
        row = f"{label} | {rest}" if label and rest else (label or rest)
        if len(row.split()) <= chunk_size:
            if row.strip():
                result.append(row)
            continue
        prefix = f"{label} | " if label else ""
        budget = chunk_size - len(prefix.split())
        if budget <= 1 or not rest:
            # Extreme first-cell lengths cannot fit in every chunk. Preserve
            # the row's content and never join with another row.
            result.extend(split_text(row, chunk_size, chunk_overlap))
            continue
        parts = split_text(rest, budget, min(chunk_overlap, budget - 1))
        result.extend(prefix + part for part in parts)
    return result


def _heading(block):
    words = block.split()
    return (2 <= len(words) <= 18 and block.isupper()
            and any(c.isalpha() for c in block))


def _column_chunks(text, chunk_size, chunk_overlap):
    """Keep layout paragraphs and short headings together without inventing text.

    Join obvious lowercase continuations, such as a paragraph flowing into
    the next column. Long paragraphs retain the normal bounded overlap.
    """
    blocks = [" ".join(b.split()) for b in re.split(r"\n\s*\n", clean_text(text)) if b.strip()]
    units = []
    pending = []
    for block in blocks:
        if _heading(block):
            pending.append(block)
            continue
        if pending:
            units.append(" ".join(pending + [block]))
            pending = []
        elif units and block[0].islower() and not re.search(r"[.!?]$", units[-1]):
            units[-1] += " " + block
        else:
            units.append(block)
    if pending:
        units.append(" ".join(pending))
    # Include each paragraph on its own, plus adjacent pairs only where the
    # next paragraph has explicit dependency wording. Do not cross headings.
    output = []
    for i, unit in enumerate(units):
        output.extend(split_text(unit, chunk_size, chunk_overlap))
        if i and re.match(r"(?:in (?:these|those|such) cases|in the case of|"
                          r"however|in addition|otherwise|this|these|those)\b", unit, re.I):
            combined = units[i-1] + " " + unit
            if len(combined.split()) <= chunk_size:
                output.append(combined)
    return list(dict.fromkeys(output))


def _page_chunks(page, chunk_size, chunk_overlap):
    sections = page.get("content_sections")
    if not sections:
        if page.get("layout") == "columns":
            return _column_chunks(page["text"], chunk_size, chunk_overlap)
        return split_text(page["text"], chunk_size, chunk_overlap)
    output = []
    for section in sections:
        if section.get("kind") == "table_row":
            output.extend(_table_row_chunks(section["cells"], chunk_size, chunk_overlap))
        else:
            output.extend(split_text(section["text"], chunk_size, chunk_overlap))
    return output


def chunk_document(
    document,
    chunk_size=120,
    chunk_overlap=20
):
    """
    Create document chunks with source metadata.
    """

    # Validate parameters even when a document has no text or only short rows.
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size.")
    all_chunks = []

    for page in document["pages"]:

        page_chunks = _page_chunks(
            page,
            chunk_size,
            chunk_overlap
        )

        for index, text in enumerate(
            page_chunks, start=1
        ):

            chunk_id = (
                f'{document["filename"]}'
                f'_page_{page["page_number"]}'
                f'_chunk_{index}'
            )

            all_chunks.append({
                "chunk_id": chunk_id,
                "filename": document["filename"],
                "page_number": page["page_number"],
                "chunk_number": index,
                "text": text,
                "word_count": len(text.split())
            })

    return all_chunks

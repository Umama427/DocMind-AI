"""Local, bounded PDF previews; never modify the uploaded PDF."""
import hashlib
import math
import re
import pymupdf


def resolve_source(source, uploads, signature):
    """Resolve a citation only through its content-addressed chunk identity."""
    match = re.match(r'^\d+_([0-9a-f]{64})_', str(source.get('chunk_id', '')))
    if not match or len(uploads) != len(signature or ()):
        return None
    digest = match.group(1)
    for upload, (name, sha) in zip(uploads, signature):
        if name == source.get('filename') and sha == digest and upload.name == name:
            data = upload.getvalue()
            if hashlib.sha256(data).hexdigest() == digest:
                return data
    return None


def render_page(data, page_number, zoom=100, evidence=''):
    """Return PNG, page count and whether a unique literal line was highlighted."""
    if type(page_number) is not int or page_number < 1 or zoom not in (75, 100, 150, 200):
        raise ValueError('Invalid page or zoom.')
    with pymupdf.open(stream=data, filetype='pdf') as doc:
        if doc.needs_pass or page_number > len(doc):
            raise ValueError('Page unavailable.')
        page = doc[page_number - 1]
        highlighted = False
        # Match a complete native line, not a guessed location or a repeated phrase.
        normalize = lambda s: ' '.join(s.split())
        target = normalize(evidence)
        if target and len(target.split()) >= 4 and len(target) <= 1000 and not page.rotation:
            try:
                lines = []
                for block in page.get_text('dict', flags=pymupdf.TEXTFLAGS_TEXT)['blocks']:
                    for line in block.get('lines', []):
                        text = normalize(''.join(s['text'] for s in line['spans']))
                        if text == target and tuple(line['dir']) == (1.0, 0.0):
                            lines.append(line['bbox'])
                if len(lines) == 1:
                    annot = page.add_highlight_annot(pymupdf.Rect(lines[0]))
                    annot.update()
                    highlighted = True
            except Exception:
                # Reopen pristine page if annotation failed midway.
                return render_page(data, page_number, zoom, '')
        scale = min(1.5 * zoom / 100, math.sqrt(6_000_000 / max(1, page.rect.get_area())))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        return pix.tobytes('png'), len(doc), highlighted

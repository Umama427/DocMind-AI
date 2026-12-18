
import os
import re
import math
from collections import Counter
from pathlib import Path

import pymupdf

OCR_LANGUAGE = "eng"
OCR_DPI = 300
MAX_OCR_PIXELS = 16_000_000
SPARSE_WORD_LIMIT = 20
LARGE_IMAGE_FRACTION = 0.50


def _column_text(page):
    """Return ordered blocks for clear two-column text bands, or None."""
    blocks = [b for b in page.get_text("blocks", sort=False)
              if b[6] == 0 and b[4].strip()]
    width = page.rect.width
    # Identify substantial, similarly sized blocks in opposite columns.
    candidates = [b for b in blocks if 0.30 * width <= b[2]-b[0] <= 0.48 * width
                  and len(b[4].split()) >= 12]
    bands = []
    for left in candidates:
        for right in candidates:
            if (right[0] - left[0] >= 0.40 * width
                    and left[2] <= right[0]
                    and min(left[3], right[3]) > max(left[1], right[1])):
                bands.append([min(left[1], right[1]), max(left[3], right[3]),
                              (left[2] + right[0]) / 2])
    if not bands:
        return None

    # Merge vertically overlapping pairs into a section, not a whole page.
    merged = []
    for top, bottom, split in sorted(bands):
        if (merged and top <= merged[-1][1] + 12
                and abs(split-merged[-1][2]) < width*0.08
                and not any(b[1] >= merged[-1][1] - 1 and b[3] <= top + 1
                            and b[0] < split < b[2] for b in blocks)):
            merged[-1][1] = max(bottom, merged[-1][1])
        else:
            merged.append([top, bottom, split])
    remaining = list(blocks)
    output = []
    for top, bottom, split in merged:
        before = [b for b in remaining if b[1] < top-2]
        output.extend(sorted(before, key=lambda b: (b[1], b[0])))
        remaining = [b for b in remaining if b not in before]
        section = [b for b in remaining if b[1] <= bottom and b[3] >= top
                   and (b[2] <= split+2 or b[0] >= split-2)]
        output.extend(sorted(section, key=lambda b: (b[0] >= split, b[1], b[0])))
        remaining = [b for b in remaining if b not in section]
    output.extend(sorted(remaining, key=lambda b: (b[1], b[0])))
    return "\n\n".join(b[4].strip() for b in output)


def extract_page_text(page):
    """Use column-aware ordering for clear two-column text bands."""
    return _column_text(page) or page.get_text("text", sort=True).strip()


def _tokens(text):
    return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)


def _ocr_candidate(page, native_text):
    """Return True for image-only or sparse-text image-dominant pages."""
    words = _tokens(native_text)
    if len(words) > SPARSE_WORD_LIMIT:
        return False
    images = page.get_image_info()
    if not words:
        return bool(images)
    area = page.rect.get_area()
    if area <= 0:
        return False
    return any(
        (pymupdf.Rect(info["bbox"]) & page.rect).get_area()
        >= LARGE_IMAGE_FRACTION * area
        for info in images
    )


def _resolve_tessdata():
    """Use an explicit configuration, then the verified Windows install."""
    configured = os.environ.get("TESSDATA_PREFIX")
    if configured:
        return configured
    if os.name == "nt":
        root = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        default = root / "Tesseract-OCR" / "tessdata"
        if (default / "eng.traineddata").is_file():
            return str(default)
    return None  # Let PyMuPDF locate its language data.


def _ocr_text(page, native_text):
    # Limit full-page raster size on unusually large PDFs. Partial OCR may
    # still use the embedded image's native resolution.
    area = page.rect.get_area()
    dpi = min(OCR_DPI, max(1, int(72 * math.sqrt(MAX_OCR_PIXELS / max(area, 1)))))
    kwargs = dict(language=OCR_LANGUAGE, dpi=dpi, full=not bool(_tokens(native_text)))
    tessdata = _resolve_tessdata()
    if tessdata is not None:
        kwargs["tessdata"] = tessdata
    textpage = page.get_textpage_ocr(**kwargs)
    return page.get_text("text", textpage=textpage, sort=True).strip()


def extract_page_with_ocr(page, enable_ocr=True):
    """Preserve native text on failure; report OCR outcome per page."""
    native = extract_page_text(page)
    method = "native" if native else "empty"
    if not enable_ocr or not _ocr_candidate(page, native):
        return native, method, False, None
    try:
        recognized = _ocr_text(page, native)
        original_tokens = Counter(_tokens(native))
        recognized_tokens = Counter(_tokens(recognized))
        # Partial OCR must preserve native words and add meaningful content.
        if not recognized_tokens or original_tokens - recognized_tokens:
            return native, method, True, "OCR returned no usable text or did not preserve native text."
        if len(_tokens(recognized)) <= len(_tokens(native)):
            return native, method, True, "OCR added no usable text."
        return recognized, "mixed" if original_tokens else "ocr", True, None
    except Exception as exc:
        return native, method, True, f"OCR failed ({type(exc).__name__}): {exc}"


def _characters(text):
    """Compare visible characters independently of extraction reading order."""
    return Counter(c for c in text if not c.isspace())


def _axis_edges(values, tolerance=0.5):
    edges = []
    for value in sorted(values):
        if not edges or value - edges[-1] > tolerance:
            edges.append(value)
    return edges


def _table_sections(table, page):
    """Accept only geometrically complete grids with recoverable native text.

    A merged cell is reused only where its actual rectangle spans a slot.
    A full-width merged cell is a standalone section, not a data record.
    No forward filling or model-generated cell text is used.
    """
    if table.col_count < 2 or table.row_count < 2:
        return None
    cells = {}
    for row, values in zip(table.rows, table.extract()):
        for bbox, value in zip(row.cells, values):
            if bbox is not None:
                key = tuple(bbox)
                if key in cells and cells[key] != (value or '').strip():
                    return None
                cells[key] = (value or '').strip()
    if not cells or not any(cells.values()):
        return None
    xs = _axis_edges([v for b in cells for v in (b[0], b[2])])
    ys = _axis_edges([v for b in cells for v in (b[1], b[3])])
    if len(xs) != table.col_count + 1 or len(ys) != table.row_count + 1:
        return None
    # Do not replace the original text if the table extractor dropped content.
    original = page.get_text('text', clip=pymupdf.Rect(table.bbox))
    if _characters(original) != _characters(' '.join(cells.values())):
        # Some table extractors omit punctuation at a cell boundary. Try the
        # exact cell rectangles before rejecting the grid entirely.
        clipped = {b: page.get_text('text', clip=pymupdf.Rect(b), sort=True).strip()
                   for b in cells}
        if _characters(original) != _characters(' '.join(clipped.values())):
            return None
        cells = clipped
    sections = []
    for top, bottom in zip(ys, ys[1:]):
        row_keys = []
        for left, right in zip(xs, xs[1:]):
            x, y = (left+right)/2, (top+bottom)/2
            hits = [b for b in cells if b[0] < x < b[2] and b[1] < y < b[3]]
            if len(hits) != 1:
                return None
            if hits[0] not in row_keys:
                row_keys.append(hits[0])
        values = [' '.join(cells[b].split()) for b in row_keys]
        if not any(values):
            continue
        # Preserve blank cells as blanks; never infer a value for them.
        sections.append({'kind': 'table_row' if len(values) > 1 else 'text',
                         'text': '\n'.join(values).strip(),
                         'cells': values})
    return sections or None


# Conservative reconstruction of closed, axis-aligned ruled grids.
# Use PDF drawing geometry, not the version-dependent layout table detector.
_GRID_TOL = 0.8


def _ruled_segments(page):
    horizontal, vertical = [], []
    def add(x0, y0, x1, y1):
        if abs(y1-y0) < 0.1 and abs(x1-x0) >= 4:
            horizontal.append(((y0+y1)/2, min(x0,x1), max(x0,x1)))
        elif abs(x1-x0) < 0.1 and abs(y1-y0) >= 4:
            vertical.append(((x0+x1)/2, min(y0,y1), max(y0,y1)))
    for path in page.get_drawings():
        kind = path.get('type', '')
        if path.get('dashes', '[] 0') not in ('[] 0', '[] 0.0', '', None):
            continue
        for item in path['items']:
            if item[0] == 'l' and 's' in kind:
                a,b = item[1:3]
                add(a.x,a.y,b.x,b.y)
            elif item[0] == 're':
                r = item[1]
                # Thin filled rectangles are common PDF table borders.
                if r.height <= 2 and r.width >= 4:
                    add(r.x0,(r.y0+r.y1)/2,r.x1,(r.y0+r.y1)/2)
                elif r.width <= 2 and r.height >= 4:
                    add((r.x0+r.x1)/2,r.y0,(r.x0+r.x1)/2,r.y1)
                elif 's' in kind:
                    add(r.x0,r.y0,r.x1,r.y0)
                    add(r.x0,r.y1,r.x1,r.y1)
                    add(r.x0,r.y0,r.x0,r.y1)
                    add(r.x1,r.y0,r.x1,r.y1)
    def normalize(segments):
        groups = []
        for c,a,b in sorted(segments):
            if not groups or c-groups[-1][0] > _GRID_TOL:
                groups.append((c, []))
            groups[-1][1].append((a,b))
        result=[]
        for c, intervals in groups:
            joined=[]
            for a,b in sorted(intervals):
                if joined and a <= joined[-1][1]+_GRID_TOL:
                    joined[-1][1]=max(joined[-1][1],b)
                else:
                    joined.append([a,b])
            result.extend((c,a,b) for a,b in joined)
        return result
    return normalize(horizontal), normalize(vertical)


def _geometry_tables(page):
    from types import SimpleNamespace
    h,v = _ruled_segments(page)
    if len(h)+len(v)>1200:
        return []
    # Group segments by actual intersections; disconnected decorative lines
    # do not become part of a grid.
    parent=list(range(len(h)+len(v)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def union(i,j):
        parent[root(i)]=root(j)
    t=_GRID_TOL
    for i,(y,a,b) in enumerate(h):
        for j,(x,c,d) in enumerate(v):
            if a-t<=x<=b+t and c-t<=y<=d+t:
                union(i,len(h)+j)
    groups={}
    for i,s in enumerate(h+v):
        groups.setdefault(root(i), [[],[]])[i>=len(h)].append(s)
    tables=[]
    for hh,vv in groups.values():
        xs=sorted({s[0] for s in vv}); ys=sorted({s[0] for s in hh})
        if len(xs)<3 or len(ys)<3:
            continue
        if (len(xs)-1)*(len(ys)-1)>3000 or min(b-a for a,b in zip(xs,xs[1:]))<4 or min(b-a for a,b in zip(ys,ys[1:]))<4:
            return []
        def boundary(segs,c,a,b):
            # A partly drawn edge is ambiguous: do not interpret it as a merge.
            intervals=[(u,w) for z,u,w in segs if z==c]
            if any(u<=a+t and w>=b-t for u,w in intervals):
                return True
            if any(min(w,b)-max(u,a)>t for u,w in intervals):
                raise ValueError('Partial cell boundary')
            return False
        nr,nc=len(ys)-1,len(xs)-1
        try:
            if not all(boundary(hh,y,xs[0],xs[-1]) for y in (ys[0],ys[-1])) or not all(boundary(vv,x,ys[0],ys[-1]) for x in (xs[0],xs[-1])):
                return []
            # Reject dangling strokes inside or outside the candidate rectangle.
            for segs,axis in ((hh,xs),(vv,ys)):
                if any(not any(abs(a-z)<=t for z in axis) or not any(abs(b-z)<=t for z in axis) for _,a,b in segs):
                    return []
            p=list(range(nr*nc))
            def find(i):
                while p[i]!=i:
                    p[i]=p[p[i]]; i=p[i]
                return i
            def join(i,j):
                p[find(i)]=find(j)
            for r in range(nr):
                for c in range(nc):
                    i=r*nc+c
                    if c+1<nc and not boundary(vv,xs[c+1],ys[r],ys[r+1]):
                        join(i,i+1)
                    if r+1<nr and not boundary(hh,ys[r+1],xs[c],xs[c+1]):
                        join(i,i+nc)
            cells={}
            for r in range(nr):
                for c in range(nc):
                    cells.setdefault(find(r*nc+c),[]).append((r,c))
            slots={}; values={}
            for positions in cells.values():
                r0=min(r for r,c in positions); r1=max(r for r,c in positions)
                c0=min(c for r,c in positions); c1=max(c for r,c in positions)
                if len(positions)!=(r1-r0+1)*(c1-c0+1):
                    return []
                # No internal stroke may contradict a rectangular merged cell.
                for r,c in positions:
                    if c<c1 and boundary(vv,xs[c+1],ys[r],ys[r+1]): return []
                    if r<r1 and boundary(hh,ys[r+1],xs[c],xs[c+1]): return []
                box=(xs[c0],ys[r0],xs[c1+1],ys[r1+1])
                values[box]={}
                for pos in positions: slots[pos]=box
            # Assign each word exactly once by its center. Rectangle clipping
            # can duplicate a glyph touching the border of adjacent cells.
            for x0,y0,x1,y1,word,block,line,index in page.get_text('words'):
                x,y=(x0+x1)/2,(y0+y1)/2
                if not (xs[0]<x<xs[-1] and ys[0]<y<ys[-1]):
                    continue
                hits=[b for b in values if b[0]<x<b[2] and b[1]<y<b[3]]
                if len(hits)!=1:
                    return []
                b=hits[0]
                if x0<b[0]-5 or y0<b[1]-5 or x1>b[2]+5 or y1>b[3]+5:
                    return []
                values[b].setdefault((block,line),[]).append((index,x0,y0,word))
            values={b:'\n'.join(' '.join(w[3] for w in sorted(line))
                               for line in sorted(lines.values(),key=lambda l:(min(w[2] for w in l),min(w[1] for w in l))))
                    for b,lines in values.items()}
            rows=[SimpleNamespace(cells=[slots[r,c] for c in range(nc)]) for r in range(nr)]
            matrix=[[values[b] for b in row.cells] for row in rows]
            tables.append(SimpleNamespace(bbox=(xs[0],ys[0],xs[-1],ys[-1]),row_count=nr,col_count=nc,rows=rows,extract=lambda m=matrix:m))
        except ValueError:
            return []
    return tables


def extract_structured_page(page, native_text):
    """Return ordered sections for verified ruled tables; otherwise use legacy text.

    Native text outside table rectangles is kept in reading order. Ambiguous
    grids, rotated pages and overlapping detected tables fall back unchanged.
    """
    if not native_text or page.rotation or not hasattr(page, 'get_drawings'):
        return None
    try:
        # Ruling lines are required. Do not mistake ordinary columns for tables.
        tables = _geometry_tables(page)
        accepted = []
        for table in tables:
            sections = _table_sections(table, page)
            if sections is None:
                # Do not partially restructure a page with an ambiguous table.
                return None
            rect = pymupdf.Rect(table.bbox)
            if any((rect & prior).get_area() > 0 for prior, _ in accepted):
                return None
            accepted.append((rect, sections))
        if not accepted:
            return None
        # Rebuild non-table text by native word/line geometry, excluding table
        # words exactly once. This includes headers, footers and side notes.
        outside = {}
        for x0, y0, x1, y1, word, block, line, index in page.get_text('words'):
            point = pymupdf.Point((x0+x1)/2, (y0+y1)/2)
            if any(rect.contains(point) for rect, _ in accepted):
                continue
            outside.setdefault((block, line), []).append((index, x0, y0, word))
        items = [(r.y0, r.x0, sections) for r, sections in accepted]
        for words in outside.values():
            text = ' '.join(w[3] for w in sorted(words))
            items.append((min(w[2] for w in words), min(w[1] for w in words),
                          [{'kind': 'text', 'text': text}]))
        # Adjacent ordinary lines are joined so normal prose is not fragmented.
        output = []
        for _, _, sections in sorted(items, key=lambda x: (x[0], x[1])):
            for section in sections:
                if (section['kind'] == 'text' and 'cells' not in section and output
                        and output[-1]['kind'] == 'text' and 'cells' not in output[-1]):
                    output[-1]['text'] += '\n' + section['text']
                else:
                    output.append(section.copy())
        # On pages without repeated merged cells, this also validates that no
        # outside text was lost. Repeated span values are legitimate, so only
        # reject a missing character, not extra repetitions.
        original = _characters(page.get_text('text'))
        recovered = _characters(' '.join(s['text'] for s in output))
        if original - recovered:
            return None
        return output
    except Exception:
        # Extraction must remain usable on versions or PDFs with unsupported
        # table geometry. Keep original text rather than invent relationships.
        return None


def extract_pdf_text(pdf_bytes, filename, *, enable_ocr=True):
    """
    Extract text and metadata from a PDF document.
    """

    pages = []
    total_words = 0

    # Open PDF from memory
    with pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    ) as document:

        # Check password protection
        if document.needs_pass:
            raise ValueError(
                "This PDF is password protected."
            )

        total_pages = len(document)

        # Extract text page by page
        for page_number, page in enumerate(
            document, start=1
        ):

            text, method, attempted, error = extract_page_with_ocr(page, enable_ocr)

            sections = extract_structured_page(page, text) if method == "native" else None
            if sections:
                text = "\n\n".join(section["text"] for section in sections)

            word_count = len(text.split())

            total_words += word_count

            # Store page information
            pages.append({
                "filename": filename,
                "page_number": page_number,
                "text": text,
                "word_count": word_count,
                "extraction_method": method,
                "ocr_attempted": attempted,
                "ocr_error": error
            })
            if sections:
                pages[-1]["content_sections"] = sections
            elif method == "native" and _column_text(page) is not None:
                # Enable paragraph-aware chunking only for confirmed column pages.
                pages[-1]["layout"] = "columns"

    # Return document information
    return {
        "filename": filename,
        "total_pages": total_pages,
        "total_words": total_words,
        "pages_with_text": sum(
            1 for page in pages if page["text"]
        ),
        "pages": pages,
        "ocr_pages": sum(p["extraction_method"] in ("ocr", "mixed") for p in pages),
        "ocr_attempted_pages": sum(p["ocr_attempted"] for p in pages),
        "ocr_failed_pages": sum(p["ocr_error"] is not None for p in pages),
        "ocr_warnings": [
            {"page_number": p["page_number"], "message": p["ocr_error"]}
            for p in pages if p["ocr_error"] is not None
        ]
    }


def process_pdf_file(file_path, *, enable_ocr=True):
    """
    Read a local PDF file and extract its content.
    """

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"PDF file not found: {file_path}"
        )

    return extract_pdf_text(
        path.read_bytes(),
        path.name,
        enable_ocr=enable_ocr
    )

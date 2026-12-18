import hashlib
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

from modules.pdf_processor import extract_pdf_text
from modules.pdf_source_viewer import resolve_source, render_page
from modules.text_chunker import chunk_document
from modules.embedding_engine import generate_chunk_embeddings
from modules.vector_store import build_vector_index, select_document_index
from modules.rag_engine import answer_question
from modules.answer_formatter import format_answer, focus_answer
from modules.summary_engine import summarize_document
from modules.response_cache import make_cache_key, get_cached_response, store_cached_response
from modules.conversation_memory import memory_scope, resolve_follow_up
from modules.llm_engine import LLM_MODEL


# PAGE CONFIGURATION AND EXISTING CSS
st.set_page_config(page_title="DocuMind AI", page_icon="✦", layout="wide",
                   initial_sidebar_state="expanded")
css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    st.html(css_path)
else:
    st.warning("Custom CSS file not found.")

# SESSION STATE
state = st.session_state
for key, value in {
    "conversations": [{"title": "New Conversation", "messages": []}],
    "active_chat": 0,
    "navigation": "AI Assistant",
    "document_signature": None,
    "processed_documents": [],
    "document_chunks": [],
    "processing_errors": [],
    "processing_time": 0.0,
    "vector_index": None,
    "index_time": 0.0,
    "index_error": "",
    "document_summaries": {},
    "response_cache": {},
    "memory_epoch": 0,
}.items():
    if key not in state:
        state[key] = value


def new_conversation():
    if state.conversations[state.active_chat]["messages"]:
        state.conversations.append({"title": "New Conversation", "messages": []})
        state.active_chat = len(state.conversations) - 1
    state.navigation = "AI Assistant"


def open_conversation(index):
    state.active_chat = index
    state.navigation = "AI Assistant"


def open_summary():
    state.navigation = "Document Summary"


def reset_processing():
    state.memory_epoch = getattr(state, "memory_epoch", 0) + 1
    state.document_summaries = {}
    state.response_cache = {}
    state.processed_documents = []
    state.document_chunks = []
    state.processing_errors = []
    state.processing_time = 0.0
    state.vector_index = None
    state.index_time = 0.0
    state.index_error = ""


def extraction_stats(documents):
    """Count actual extraction metadata; never assume legacy pages used OCR."""
    counts = dict(native=0, ocr=0, mixed=0, empty=0, failed=0,
                  attempted=0, unknown=0)
    for doc in documents:
        for page in doc.get("pages", []):
            method = page.get("extraction_method")
            if method in ("native", "ocr", "mixed", "empty"):
                counts[method] += 1
            else:
                counts["unknown"] += 1
            counts["failed"] += bool(page.get("ocr_error"))
            counts["attempted"] += page.get("ocr_attempted") is True
    return counts


def render_ocr_analytics(documents):
    counts = extraction_stats(documents)
    st.subheader("OCR Intelligence")
    st.caption("Selective English OCR · Local Tesseract engine · Processed documents only")
    c1, c2 = st.columns(2)
    c1.metric("Native text pages", counts["native"])
    c2.metric("OCR processed pages", counts["ocr"] + counts["mixed"])
    c1.metric("Pages without text", counts["empty"])
    c2.metric("OCR failures", counts["failed"])
    st.caption(f'Image-only OCR: {counts["ocr"]} · Mixed text + OCR: {counts["mixed"]} · OCR attempts: {counts["attempted"]}')
    if counts["unknown"]:
        st.info(f'{counts["unknown"]} page(s) have no extraction-method metadata. Reprocess to update these statistics.')
    if counts["failed"]:
        st.warning("Some OCR attempts failed. Available native text was retained; answers and summaries may be incomplete.")
    elif counts["ocr"] + counts["mixed"]:
        st.success("OCR returned usable text for the reported OCR-processed pages.")
    elif not counts["unknown"]:
        st.caption("No OCR text was needed or recovered for these pages.")
    st.caption("Failure counts can overlap native or empty pages. Pages without text are not necessarily blank. OCR success does not guarantee recognition accuracy.")


def preview_text(page):
    """Compact OCR line spacing for display only; retain the stored source."""
    text = page.get("text", "")
    if page.get("extraction_method") in ("ocr", "mixed"):
        return "\n".join(line for line in text.splitlines() if line.strip())
    return text


def process_documents(documents, signature):
    # Replace old data, never append to a previous index.
    reset_processing()
    start = time.perf_counter()
    progress = st.progress(0)
    try:
        with st.spinner("Step 1 of 2 · Extracting PDF text, applying OCR where needed and creating searchable passages..."):
            for i, document in enumerate(documents):
                try:
                    result = extract_pdf_text(document.getvalue(), document.name)
                    if result["total_words"] == 0:
                        failed_pages = [str(p["page_number"]) for p in result.get("pages", []) if p.get("ocr_error")]
                        detail = (" OCR failed on page(s): " + ", ".join(failed_pages) + ".") if failed_pages else ""
                        raise ValueError("No usable text found after extraction." + detail)
                    result["document_id"] = signature[i][1]
                    result["upload_index"] = i
                    chunks = chunk_document(result, chunk_size=120, chunk_overlap=20)
                    if not chunks:
                        raise ValueError("No text chunks were created.")
                    for chunk in chunks:
                        chunk["document_id"] = result["document_id"]
                        chunk["chunk_id"] = f'{i}_{result["document_id"]}_{chunk["chunk_id"]}'
                    result["total_chunks"] = len(chunks)
                    state.processed_documents.append(result)
                    state.document_chunks.extend(chunks)
                except Exception as error:
                    state.processing_errors.append(f"{document.name}: {error}")
                progress.progress((i + 1) / len(documents))
    finally:
        progress.empty()
        state.processing_time = round(time.perf_counter() - start, 3)

    if state.document_chunks:
        start = time.perf_counter()
        try:
            with st.spinner("Step 2 of 2 · Creating local embeddings and building the search index..."):
                embeddings = generate_chunk_embeddings(state.document_chunks)
                index = build_vector_index(embeddings)
                if index.ntotal != len(state.document_chunks):
                    raise RuntimeError("Vector and chunk counts do not match.")
                state.vector_index = index
        except Exception as error:
            state.index_error = str(error)
        finally:
            state.index_time = round(time.perf_counter() - start, 3)


def index_ready():
    return (state.vector_index is not None
            and state.vector_index.ntotal > 0
            and state.vector_index.ntotal == len(state.document_chunks))


def format_result_for_display(result):
    """Format verified answers only, without changing the backend result."""
    original = result["answer"]
    if result.get("status") != "answered":
        return original
    try:
        parts = result.get("sub_results")
        if parts:
            # IDs are already remapped by the backend. Preserve the headings.
            if any(part["status"] != "answered" for part in parts):
                return original
            original_blocks = [
                f'**{i}. {part["question"]}**\n\n{part["answer"]}'
                for i, part in enumerate(parts, start=1)
            ]
            # Fall back if the backend uses an unexpected answer structure.
            if "\n\n".join(original_blocks) != original:
                return original
            return "\n\n".join(
                f'**{i}. {part["question"]}**\n\n'
                + (focus_answer(part["answer"], part["question"], result.get("cited_sources", []), part["status"])
                   or format_answer(part["answer"], part["status"]))
                for i, part in enumerate(parts, start=1)
            )
        return (focus_answer(original, result.get("question"), result.get("cited_sources", []), result["status"])
                or format_answer(original, result["status"]))
    except Exception:
        # Presentation must never block a verified backend answer.
        return original


def scope_label(document):
    if document is None:
        return "All processed documents"
    return f'{document["upload_index"] + 1}. {document["filename"]}'


def generate_answer(question, document=None, use_cache=True):
    """Connect the tested RAG backend to the existing chat interface."""
    label = scope_label(document)
    if not documents:
        return {"content": "Please upload a PDF document using the sidebar.", "search_scope": label}
    if not index_ready():
        return {"content": "Please click Process Documents to build the search index. "
                           "If indexing failed, check Ollama and try again.", "search_scope": label}
    try:
        if document is not None and not any(
            item["upload_index"] == document["upload_index"]
            and item["document_id"] == document["document_id"]
            and item["filename"] == document["filename"]
            for item in state.processed_documents
        ):
            raise ValueError("The selected document is no longer available. Reprocess documents.")
        cache_start = time.perf_counter()
        cache_key = make_cache_key(state.document_signature, document, question) if use_cache else None
        cached = get_cached_response(state.response_cache, cache_key) if use_cache else None
        if cached is not None:
            cached["cache_hit"] = True
            cached["cache_lookup_time"] = time.perf_counter() - cache_start
            return cached
        index, chunks = select_document_index(state.vector_index, state.document_chunks, document)
    except Exception as error:
        return {"content": f"Could not prepare the selected search scope: {error}",
                "status": "error", "sources": [], "search_scope": label}
    try:
        with st.spinner("Searching the selected documents, selecting evidence and checking the answer locally..."):
            result = answer_question(
                question=question,
                index=index,
                chunks=chunks,
                top_k=3,
            )
        status = result["status"]
        # Distinguish failed validation from genuinely missing evidence.
        content = format_result_for_display(result)
        if status == "invalid_citations":
            content = "I could not verify the generated source citations. Please rephrase your question and try again."
        elif status == "incomplete_generation":
            content = "The model did not finish its answer. Please try a shorter question."
        response = {
            "content": content,
            "search_scope": label,
            "cache_hit": False,
            "status": status,
            "safeguard_reason": result.get("safeguard_reason"),
            # Preserve cited sources for complete and partial answers.
            "sources": result["cited_sources"] if status in ("answered", "partial_answer") else [],
            "search_time": result["retrieval_time"],
            "generation_time": result["generation_time"],
            # Optional presentation metrics from the existing backend.
            "decomposition_time": result.get("decomposition_time"),
            "reranking_time": result.get("reranking_time"),
            "verification_time": result.get("verification_time"),
            "total_time": result["total_time"],
            "retrieval_count": result["retrieval_count"],
            "top_similarity_score": result["top_similarity_score"],
            "similarity_threshold": result["similarity_threshold"],
            "model": result["model"],
            "finish_reason": result.get("finish_reason"),
            "generated_tokens": result["generated_tokens"],
            "input_tokens": result["input_tokens"],
            "tokens_per_second": result["tokens_per_second"],
        }
        if status == "answered" and content != result["answer"]:
            response["original_answer"] = result["answer"]
        if use_cache:
            store_cached_response(state.response_cache, cache_key, response)
        return response
    except Exception as error:
        return {"content": f"AI request failed: {error}. Check that Ollama is running and try again.",
                "status": "error", "sources": [], "search_scope": label}


def generate_conversational_answer(question, document, history):
    """Resolve references before retrieval; use only this conversation's prior turns."""
    if not documents or not index_ready():
        return generate_answer(question, document)
    if document is not None and not any(
        all(item[key] == document[key] for key in ("upload_index", "document_id", "filename"))
        for item in state.processed_documents
    ):
        return generate_answer(question, document)
    scope = memory_scope(state.document_signature, document,
                         state.processed_documents, state.memory_epoch)
    with st.spinner("Checking whether your question refers to earlier messages..."):
        decision = resolve_follow_up(question, history, scope)
    if decision["status"] == "clarify":
        return {"content": "Could you restate your question with the specific subject or name? I could not safely resolve the reference from this conversation and document scope.",
                "status": "clarification_needed", "sources": [],
                "search_scope": scope_label(document), "memory_scope": scope,
                "memory_time": decision["seconds"]}
    resolved = decision["status"] == "resolved"
    # A follow-up is freshly retrieved and verified. Do not read or write the
    # answer cache for context-dependent requests, even if the rewrite repeats.
    response = dict(generate_answer(decision["question"], document, use_cache=not resolved))
    response["memory_scope"] = scope
    if resolved:
        response["resolved_question"] = decision["question"]
        response["memory_time"] = decision["seconds"]
        if "total_time" in response:
            response["total_time"] = round(response["total_time"] + decision["seconds"], 3)
    return response


def pdf_preview_markup(png, zoom):
    """Build a local, scrollable preview from generated PNG bytes only.

    Zoom is relative to the available viewer width: 100% fits the width.
    Do not interpolate filenames, evidence, PDF text or other uploaded content.
    """
    import base64
    if type(zoom) is not int or zoom not in (75, 100, 150, 200):
        raise ValueError("Invalid display zoom.")
    if not isinstance(png, bytes) or not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid preview image.")
    encoded = base64.b64encode(png).decode("ascii")
    return (
        '<div class="dm-pdf-viewport" role="region" '
        'aria-label="Scrollable original PDF page" tabindex="0" '
        'style="box-sizing:border-box;width:100%;min-width:0;'
        'max-height: min(65vh, 650px);overflow:auto;">'
        f'<img class="dm-pdf-page" alt="Original PDF page" '
        f'src="data:image/png;base64,{encoded}" '
        f'style="display:block;width:{zoom}%;max-width:none;'
        'height:auto;margin:0 auto;">'
        '</div>'
    )


def render_pdf_preview(data, cited_page, evidence, key):
    """Render only on explicit request; widgets are isolated by source and chat."""
    if not st.checkbox("View original PDF page", key=key + "_open"):
        return
    try:
        import pymupdf
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            count = len(pdf)
            if pdf.needs_pass or type(cited_page) is not int or not 1 <= cited_page <= count:
                raise ValueError("Invalid cited page")
        page_number = st.number_input("Page (change to navigate)", min_value=1,
                                     max_value=count, value=cited_page, step=1, key=key + "_page")
        zoom = st.select_slider("Zoom", options=[75, 100, 150, 200], value=100, key=key + "_zoom",
                                help="100% fits the viewer width. Higher zoom levels enlarge the page; scroll to inspect details.")
        png, _, highlighted = render_page(data, page_number, zoom,
                                          evidence if page_number == cited_page else "")
        st.caption(f"Original PDF · Page {page_number} / {count} · {zoom}% zoom"
                   + (" · Cited page" if page_number == cited_page else f" · Citation refers to page {cited_page}"))
        try:
            st.html(pdf_preview_markup(png, zoom))
        except Exception:
            # Maintain access to the original page if the HTML renderer fails.
            st.image(png)
            st.caption("Scrollable view unavailable. Image shown with standard sizing.")
        else:
            st.caption("Scroll inside the preview to inspect the page. 100% fits the viewer width.")
        st.caption("Exact native line highlighted." if highlighted else
                   "Original page shown without highlighting; exact evidence location is not established.")
    except Exception:
        st.warning("Original page could not be rendered. The extracted source remains available.")


def render_message(message, viewer_key=None):
    is_user = message["role"] == "user"
    with st.chat_message(message["role"], avatar="👤" if is_user else "✨"):
        st.markdown("**You**" if is_user else "**DocuMind AI**")
        if message.get("time"):
            st.caption(message["time"])
        if message.get("search_scope"):
            st.caption("Search scope: " + message["search_scope"])
        if message.get("resolved_question"):
            st.caption("Follow-up resolved as:")
            st.text(message["resolved_question"])
        if message.get("memory_time") is not None:
            st.caption(f'Context resolution: {message["memory_time"]:.3f} sec')
        if message.get("cache_hit"):
            st.caption("Cached response · Reusing a previously accepted answer; no new AI generation or verification.")
        # Never interpret uploaded content or generated answers as raw HTML.
        st.write(message["content"])
        status = message.get("status")
        if status == "answered":
            st.caption("Document-grounded response · Source IDs checked; completeness is not guaranteed.")
        elif status == "partial_answer":
            st.warning("Partial answer · Some sub-questions have supporting evidence.")
        elif status == "insufficient_evidence":
            st.info("Insufficient evidence in the selected search scope.")
        elif status == "clarification_needed":
            st.info("Clarification needed · No document search was performed.")
        elif status in ("invalid_citations", "incomplete_generation", "error"):
            st.warning("Answer not verified · Please try again.")
        if message.get("safeguard_reason"):
            st.caption(message["safeguard_reason"])

        if message.get("original_answer") and status == "answered":
            st.caption("Focused or formatted excerpt · Other details and conditions may appear in the full response.")
            with st.expander("Original backend response", expanded=False):
                st.text(message["original_answer"])

        if message.get("sources"):
            st.markdown("**Sources from original response**" if message.get("original_answer")
                        else "**Cited document sources**" if status in ("answered", "partial_answer")
                        else "**Retrieved document passages**")
            for i, source in enumerate(message["sources"]):
                source_id = source.get("source_id") or f'#{source.get("rank", i + 1)}'
                label = (f'{source_id} · {source["filename"]} · '
                         f'Page {source["page_number"]} · '
                         f'Similarity {source["similarity_score"]:.4f}')
                with st.expander(label, expanded=False):
                    st.text(source["text"])
                    st.caption(f'{len(source["text"].split())} words in this passage')
                    if viewer_key is not None:
                        data = resolve_source(source, documents, state.document_signature)
                        if data is None:
                            st.caption("Original PDF unavailable or citation identity cannot be verified.")
                        else:
                            render_pdf_preview(data, source["page_number"], source["text"],
                                               f"{viewer_key}_source_{i}")
            st.caption("Source IDs identify retrieved passages; they do not guarantee every claim is correct.")

        if message.get("cache_hit"):
            with st.expander("Response analytics", expanded=False):
                c1, c2, c3 = st.columns(3)
                c1.metric("Cache lookup", f'{message["cache_lookup_time"] * 1000:.3f} ms')
                c2.metric("Original RAG time", f'{message["total_time"]:.3f} sec')
                c3.metric("New generated tokens", 0)
                st.caption("Lookup time excludes browser rendering. Original answer and source citations are reused; no fresh model check was performed.")
        elif "total_time" in message:
            with st.expander("Response analytics", expanded=False):
                c1, c2, c3 = st.columns(3)
                c1.metric("Search", f'{message["search_time"]:.3f} sec')
                c2.metric("Model + checks", f'{message["generation_time"]:.3f} sec')
                c3.metric("Total time", f'{message["total_time"]:.3f} sec')
                c1, c2 = st.columns(2)
                c1.metric("Top similarity", f'{message["top_similarity_score"]:.4f}')
                c2.metric("Generated tokens", message["generated_tokens"])
                stages = [(label, message.get(key)) for label, key in (
                    ("Query routing", "decomposition_time"),
                    ("Evidence reranking", "reranking_time"),
                    ("Verification", "verification_time"),
                ) if message.get(key) is not None]
                if stages:
                    st.caption(" · ".join(f"{label}: {seconds:.3f}s" for label, seconds in stages))
                    st.caption("Verification is included in Model + checks; do not add it twice.")
                if message.get("resolved_question"):
                    st.caption("Total time includes context resolution. Token counts cover RAG selection and verification only.")
                st.caption(f'Configured model: {message["model"]} · Retrieved passages: {message["retrieval_count"]} · '
                           f'Input tokens: {message["input_tokens"]}')
                if message.get("tokens_per_second", 0) > 0:
                    st.caption(f'Evidence selection speed: {message["tokens_per_second"]:.2f} tokens/sec (single selection call)')
                st.caption(f'Relevance threshold: {message["similarity_threshold"]:.2f}. Cosine similarity is not answer confidence.')
                if message.get("finish_reason") in ("rule_verified", "rule_rejected"):
                    st.caption("Response mode: Rule-based schedule verification · No answer-model generation required.")
                elif not message["generated_tokens"]:
                    st.caption("No generated tokens recorded for answer selection and verification. This can occur when evidence is insufficient.")
        elif "search_time" in message:
            st.caption(f'Search time: {message["search_time"]:.3f} sec · Cosine similarity is not answer confidence.')


def export_chat(chat):
    lines = ["DocuMind AI - Chat Conversation", "=" * 40, ""]
    for message in chat["messages"]:
        speaker = "You" if message["role"] == "user" else "DocuMind AI"
        lines.extend([f'{speaker} [{message.get("time", "Time not recorded")}]',
                      message["content"], ""])
        if message.get("search_scope"):
            lines.append(f'Search scope: {message["search_scope"]}')
        if message.get("resolved_question"):
            lines.append(f'Follow-up resolved as: {message["resolved_question"]}')
        if message.get("memory_time") is not None:
            lines.append(f'Context resolution: {message["memory_time"]:.3f} sec')
        if message.get("status"):
            lines.append(f'Status: {message["status"]}')
        if message.get("safeguard_reason"):
            lines.append(f'Safeguard: {message["safeguard_reason"]}')
        if message.get("cache_hit"):
            lines.extend(["Response mode: Cached (not freshly verified)",
                          f'Cache lookup: {message["cache_lookup_time"] * 1000:.3f} ms',
                          f'Original RAG time: {message["total_time"]:.3f} sec', ""])
        elif "total_time" in message:
            if message.get("finish_reason") in ("rule_verified", "rule_rejected"):
                lines.append("Response mode: Rule-based schedule verification")
            lines.extend([f'Configured model: {message["model"]}',
                          f'Total response time: {message["total_time"]:.3f} sec',
                          f'Top similarity (not confidence): {message["top_similarity_score"]:.4f}', ""])
        if message.get("original_answer") and message.get("status") == "answered":
            lines.extend(["Display: Focused or formatted excerpt; full backend response follows.",
                          "Original backend response:", message["original_answer"], ""])
        for source in message.get("sources", []):
            source_id = source.get("source_id", "")
            lines.extend([f'Source: {source_id} {source["filename"]} | Page {source["page_number"]} | '
                          f'Similarity {source["similarity_score"]:.4f}', source["text"], ""])
    return "\n".join(lines)


def export_summary(result):
    """Plain text export of the existing page excerpts and their source IDs."""
    lines = ["DocuMind AI - Document Summary", "=" * 40,
             f'Document: {result["filename"]}', f'Status: {result["status"]}',
             f'Pages fully processed: {result["pages_fully_processed"]}/{result["total_pages"]}',
             f'Sections summarized: {result["sections_summarized"]}/{result["sections_total"]}',
             f'Pages with extractable text: {result["pages_with_text"]}/{result["total_pages"]}', ""]
    for item in result["page_summaries"]:
        lines.append(f'Page {item["page_number"]} - Key points')
        lines.extend(f'- {excerpt} [{item["source_id"]}]' for excerpt in item["excerpts"])
        lines.append("")
    if result["issues"]:
        lines.append("Pages or sections requiring attention:")
        for issue in result["issues"]:
            label = f'Page {issue["page_number"]}'
            if issue["section"] is not None:
                label += f', section {issue["section"]}'
            lines.append(f'- {label}: {issue["reason"]}')
        lines.append("")
    lines.append("Check important facts and page references against the original PDF. "
                 "Processing coverage does not guarantee factual completeness.")
    return "\n".join(lines) + "\n"


def render_document_summary():
    """Summarize one processed PDF independently of the RAG index."""
    st.html('<div class="page-label">Workspace / Document Summary</div>')
    st.title("Document Summary")
    st.caption("Extractive, page-wise key points using local AI. Processing coverage is not a guarantee of factual completeness.")
    processed = state.processed_documents
    if not processed:
        st.info("Upload a PDF and click Process Documents in the sidebar first.")
        return
    signature_key = hashlib.sha256(repr(state.document_signature).encode()).hexdigest()[:16]
    choice = st.selectbox("Select a processed PDF", list(range(len(processed))),
                         format_func=lambda i: f'{i + 1}. {processed[i]["filename"]}',
                         key=f"summary_document_{signature_key}")
    document = processed[choice]
    cache_key = (document["document_id"], document["upload_index"], document["filename"])
    if st.button("Generate Summary", key="generate_full_summary", use_container_width=True):
        # Never show an old result as the outcome of a failed regeneration.
        state.document_summaries.pop(cache_key, None)
        try:
            with st.spinner("Selecting key points from all extractable pages. Longer PDFs may take more time..."):
                state.document_summaries[cache_key] = summarize_document(document)
        except Exception as error:
            st.error(f"Summary generation failed ({type(error).__name__}). Check Ollama and retry.")
    result = state.document_summaries.get(cache_key)
    if result is None:
        return
    status = result["status"]
    if status == "summarized":
        st.success("All document sections were processed successfully.")
    elif status == "partial_summary":
        st.warning("Partial summary: some pages or sections could not be summarized.")
    else:
        st.warning("No document summary could be produced.")
    st.text(result["filename"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Pages fully processed", f'{result["pages_fully_processed"]}/{result["total_pages"]}')
    c2.metric("Sections summarized", f'{result["sections_summarized"]}/{result["sections_total"]}')
    c3.metric("Summary time", f'{result["total_time"]:.2f} sec')
    st.caption(f'Pages with extractable text: {result["pages_with_text"]}/{result["total_pages"]}')
    for item in result["page_summaries"]:
        with st.container(border=True):
            st.subheader(f'Page {item["page_number"]} — Key points')
            # Preserve all excerpts, conditions and citations as plain text.
            for excerpt in item["excerpts"]:
                st.text(f'• {excerpt} [{item["source_id"]}]')
    if result["sources"]:
        with st.expander("Original cited pages"):
            for source in result["sources"]:
                st.text(f'{source["source_id"]} | {source["filename"]} | Page {source["page_number"]}')
                st.text(source["text"])
    if result["issues"]:
        with st.expander("Pages or sections requiring attention", expanded=True):
            for issue in result["issues"]:
                section = issue["section"]
                label = f'Page {issue["page_number"]}'
                if section is not None:
                    label += f', section {section}'
                st.text(f'{label}: {issue["reason"]}')
    if status in ("summarized", "partial_summary"):
        report = export_summary(result)
        st.download_button("Download Summary", data=report,
                           file_name=f'{Path(document["filename"]).stem}_summary.txt',
                           mime="text/plain", use_container_width=True)
    st.caption("Check important facts and page references against the original PDF. Summaries are stored only for this session and cleared when documents are reprocessed or changed.")


# SIDEBAR
with st.sidebar:
    st.html('''
    <div class="brand-container">
        <div class="brand-logo"><span style="color: white; font-size: 30px;">▤</span></div>
        <div>
            <div class="brand-name">documind<span class="brand-accent">.ai</span></div>
            <div class="brand-tagline">AI WORKSPACE</div>
        </div>
    </div>
    ''')
    st.button("＋ New Conversation", use_container_width=True, on_click=new_conversation)
    st.html('<div class="nav-heading">WORKSPACE</div>')
    page = st.radio("Navigation", ["AI Assistant", "My Documents", "Document Summary", "Chat History"],
                    format_func=lambda name: {"AI Assistant": "✦ AI Assistant",
                        "My Documents": "▤ My Documents", "Document Summary": "▤ Document Summary",
                        "Chat History": "◷ Chat History"}[name],
                    key="navigation", label_visibility="collapsed")
    st.divider()
    st.html('<div class="nav-heading">KNOWLEDGE BASE</div>')
    documents = st.file_uploader("Upload your PDF documents", type=["pdf"],
                                 accept_multiple_files=True, key="uploaded_documents") or []
    document_signature = tuple((doc.name, hashlib.sha256(doc.getvalue()).hexdigest())
                               for doc in documents)
    if state.document_signature != document_signature:
        reset_processing()
        state.document_signature = document_signature
    if documents:
        st.caption(f"{len(documents)} PDF(s) selected · Up to 25 MB per file")
        if st.button("⚡ Process Documents", key="process_documents", use_container_width=True):
            process_documents(documents, document_signature)
        if state.processed_documents:
            st.caption(f"{len(state.processed_documents)} of {len(documents)} PDF(s) processed")
            st.caption(f"Text chunks: {len(state.document_chunks)}")
            st.caption(f"PDF processing: {state.processing_time:.3f} sec")
        for error in state.processing_errors:
            st.error(error)
        if index_ready():
            st.success("Search index ready")
            st.caption(f"Indexed vectors: {state.vector_index.ntotal}")
            st.caption(f"Embedding + indexing: {state.index_time:.3f} sec")
        elif state.index_error:
            st.error(f"Indexing failed: {state.index_error}")
        else:
            st.caption("Click Process Documents to prepare your knowledge base.")
    st.divider()
    st.html('<div class="nav-heading">AI ENGINE</div>')
    st.markdown("**Nomic Embed Text**")
    st.caption("Local semantic search · FAISS CPU")
    st.markdown(f"**{LLM_MODEL}**")
    st.caption("Local answer generation · Ollama")
    with st.expander("Privacy & limitations"):
        st.caption("Designed for local PDF processing and local AI models. Chat history, contextual follow-ups, summaries and answer cache are session-based. Evidence embeddings may remain in process memory until eviction or restart.")
        st.caption("Text-based PDFs work best. Selective English OCR supports some scanned pages; recognition can be incomplete. Source IDs and similarity scores do not guarantee factual accuracy. Check important answers against the original PDF.")


total_size = sum(document.size for document in documents) / (1024 * 1024)

# AI ASSISTANT PAGE
if page == "AI Assistant":
    st.html('<div class="page-label">Workspace / AI Assistant</div>')
    chat = state.conversations[state.active_chat]
    if chat["messages"]:
        st.title("AI Assistant")
        st.caption("Ask questions, inspect source passages and review response timings.")
    else:
        st.html('''
    <div class="hero-label">✦ YOUR PERSONAL AI WORKSPACE</div>
    <div class="hero-title">Knowledge, unlocked.<br><span class="hero-accent">Just ask.</span></div>
    <div class="hero-description">Explore your PDFs with local AI, inspect cited evidence and summarize documents in one workspace.</div>
    <div class="feature-tags">
        <span class="feature-tag">◇ Privacy-first</span>
        <span class="feature-tag">✦ Local AI</span>
        <span class="feature-tag">▤ Document intelligence</span>
    </div>
    ''')
    c1, c2, c3 = st.columns(3)
    c1.metric("Processed PDFs", f"{len(state.processed_documents)}/{len(documents)}")
    c2.metric("Indexed chunks", state.vector_index.ntotal if index_ready() else 0)
    c3.metric("AI Engine", "Local")
    selected_document = None
    use_conversation_memory = True
    if index_ready():
        st.caption("RAG ready · Follow-up memory uses recent questions in this conversation and document scope. Rewritten questions are searched and checked again.")
        processed = state.processed_documents
        scope_key = hashlib.sha256(repr((state.document_signature,
            [(d["upload_index"], d["document_id"]) for d in processed])).encode()).hexdigest()[:16]
        choice = st.selectbox(
            "Search scope", [None] + list(range(len(processed))),
            format_func=lambda i: scope_label(None if i is None else processed[i]),
            key=f"qa_scope_{scope_key}",
            help="Choose one processed PDF or search all processed PDFs. This applies to new questions only."
        )
        selected_document = None if choice is None else processed[choice]
        if selected_document is None:
            st.caption(f"Active documents: {len(processed)} · Indexed chunks: {len(state.document_chunks)}")
        else:
            st.caption(f'Active documents: 1 · Indexed chunks: {selected_document["total_chunks"]}')
        use_conversation_memory = st.checkbox("Use conversation context for follow-ups", value=True,
                                             key="use_conversation_memory",
                                             help="Turn off to search your exact question without using chat context.")
        if st.button("Clear answer cache", key="clear_answer_cache", help="Force fresh AI processing for repeated questions. Chat history is preserved."):
            state.response_cache.clear()
            st.caption("Answer cache cleared.")
        st.caption(f"Cached answers in this session: {len(state.response_cache)}")
    else:
        st.info("Upload text-based or scanned PDFs in the sidebar and select Process Documents to start asking questions.")
    st.divider()
    suggested_question = None
    if not chat["messages"]:
        st.html('<div class="quick-action-heading">EXPLORE YOUR DOCUMENTS</div>')
        st.caption("Full-document summaries process every extractable page of one selected PDF. Other quick actions use retrieved passages only.")
        with st.container(key="quick_actions"):
            c1, c2 = st.columns(2)
            with c1:
                st.button("📄 Summarize Document", key="summarize",
                          use_container_width=True, on_click=open_summary)
                if st.button("💬 Ask a Question", key="ask_question", use_container_width=True):
                    suggested_question = "What are the main topics discussed in the documents?"
            with c2:
                if st.button("✦ Extract Key Points", key="key_points", use_container_width=True):
                    suggested_question = "Extract the key points from the retrieved document passages."
                if st.button("🔍 Explore Information", key="explore", use_container_width=True):
                    suggested_question = "Identify important facts and insights from the documents."
    if chat["messages"]:
        left, right = st.columns([3, 1])
        with left:
            st.html('<div class="conversation-label">ACTIVE CONVERSATION</div>')
            st.write(chat["title"])
        with right:
            st.download_button("⬇ Export Chat", data=export_chat(chat),
                               file_name="documind_conversation.txt", mime="text/plain",
                               use_container_width=True)
    for message_index, message in enumerate(chat["messages"]):
        render_message(message, f"pdf_{state.active_chat}_{message_index}_{state.memory_epoch}")
    typed_question = st.chat_input("Ask anything about your documents..." if selected_document is None
                                   else "Ask anything about the selected PDF...")
    question = typed_question or suggested_question
    if question and question.strip():
        question = question.strip()
        if not chat["messages"]:
            chat["title"] = question[:45]
        prior_messages = list(chat["messages"])
        chat["messages"].append({"role": "user", "content": question,
                                 "time": datetime.now().strftime("%I:%M %p")})
        render_message(chat["messages"][-1])
        response = (generate_conversational_answer(question, selected_document, prior_messages)
                    if use_conversation_memory else generate_answer(question, selected_document))
        chat["messages"].append({"role": "assistant", **response,
                                 "time": datetime.now().strftime("%I:%M %p")})
        st.rerun()

# MY DOCUMENTS PAGE
elif page == "My Documents":
    st.html('<div class="page-label">Workspace / My Documents</div>')
    st.title("Your Documents")
    st.html('<div class="section-description">Manage and explore your personal knowledge base.</div>')
    c1, c2 = st.columns(2)
    c1.metric("Total Documents", len(documents))
    c2.metric("Total File Size", f"{total_size:.2f} MB")
    st.divider()
    processed_docs = state.processed_documents
    if processed_docs:
        st.subheader("Processing Analytics")
        st.caption("Live statistics from your successfully processed documents.")
        c1, c2 = st.columns(2)
        c1.metric("Total PDF Pages", sum(doc["total_pages"] for doc in processed_docs))
        c1.metric("Text Chunks", len(state.document_chunks))
        c2.metric("Words Extracted", sum(doc["total_words"] for doc in processed_docs))
        c2.metric("Processing Time", f"{state.processing_time:.3f} sec")
        if state.processing_errors:
            st.warning(f"{len(processed_docs)} of {len(documents)} document(s) processed; some documents could not be processed.")
        else:
            st.success(f"{len(processed_docs)} of {len(documents)} document(s) processed successfully.")
        if index_ready():
            c1, c2 = st.columns(2)
            c1.metric("Indexed Vectors", state.vector_index.ntotal)
            c2.metric("Vector Dimensions", state.vector_index.d)
            st.caption(f"Embedding + indexing: {state.index_time:.3f} sec · Cosine similarity")
        elif state.index_error:
            st.warning("PDF extraction succeeded, but vector indexing failed. Retry Process Documents.")
        st.divider()
        render_ocr_analytics(processed_docs)
        st.divider()
    else:
        st.info("Process your documents to unlock analytics and text previews.")
    st.subheader("Document Library")
    if not documents:
        st.info("No documents uploaded yet. Upload a PDF using the sidebar.")
    for i, document in enumerate(documents):
        info = next((item for item in processed_docs
                     if item.get("upload_index", -1) == i
                     and item.get("document_id") == document_signature[i][1]), None)
        with st.container(border=True):
            left, right = st.columns([3, 1])
            with left:
                st.subheader("📄 " + document.name)
                st.caption(f"{document.size / (1024 * 1024):.2f} MB")
            with right:
                if info:
                    st.success("Processed")
                else:
                    st.caption("Selected")
            if info:
                a, b, c = st.columns(3)
                a.write(f'**Pages:** {info["total_pages"]}')
                b.write(f'**Words:** {info["total_words"]}')
                c.write(f'**Chunks:** {info["total_chunks"]}')
                counts = extraction_stats([info])
                st.caption(f'Native: {counts["native"]} · OCR: {counts["ocr"] + counts["mixed"]} · No text: {counts["empty"]} · OCR failures: {counts["failed"]}')
                if counts["unknown"]:
                    st.caption("Some extraction metadata is unavailable.")
                if info["pages_with_text"] < info["total_pages"]:
                    st.warning("Some pages contain no extracted text; answers may be incomplete.")
                if info.get("ocr_warnings"):
                    with st.expander("OCR warnings"):
                        for warning in info["ocr_warnings"]:
                            st.text(f'Page {warning["page_number"]}: {warning["message"]}')
            else:
                st.caption("Waiting for successful PDF processing.")
    if documents:
        st.caption("To remove a document, click its X button in the sidebar uploader.")
    if processed_docs:
        st.divider()
        st.subheader("Extracted Text Preview")
        st.caption("Explore the actual text extracted from your PDF documents.")
        # Keys follow the actual processed collection so stale selections cannot survive file changes.
        preview_key = hashlib.sha256(repr(document_signature).encode()).hexdigest()[:16]
        selected_index = st.selectbox("Select a document", list(range(len(processed_docs))),
                                      format_func=lambda i: f'{i + 1}. {processed_docs[i]["filename"]}',
                                      key=f"preview_document_{preview_key}")
        selected_doc = processed_docs[selected_index]
        selected_page = st.selectbox("Select a page", [p["page_number"] for p in selected_doc["pages"]],
                                     format_func=lambda n: f"Page {n}",
                                     key=f"preview_page_{preview_key}_{selected_index}")
        page_data = next(p for p in selected_doc["pages"] if p["page_number"] == selected_page)
        with st.container(border=True):
            st.markdown(f"**📄 Page {selected_page}**")
            st.caption(f'{page_data["word_count"]} words extracted')
            method = page_data.get("extraction_method")
            labels = {"native": "Native text", "ocr": "OCR", "mixed": "Native text + OCR", "empty": "No extracted text"}
            st.caption("Extraction method: " + labels.get(method, "Not recorded"))
            if page_data.get("ocr_error"):
                st.warning("OCR attempt failed; any available native text is shown below.")
                st.text(page_data["ocr_error"])
            if page_data["text"]:
                if method in ("ocr", "mixed"):
                    st.caption("Preview spacing compacted; stored evidence is unchanged.")
                st.text(preview_text(page_data))
            else:
                st.warning("No extractable text on this page.")

# DOCUMENT SUMMARY PAGE
elif page == "Document Summary":
    render_document_summary()

# CHAT HISTORY PAGE
elif page == "Chat History":
    st.html('<div class="page-label">Workspace / Chat History</div>')
    st.title("Chat History")
    st.html('<div class="section-description">Revisit your previous conversations.</div>')
    saved_chats = [(i, chat) for i, chat in enumerate(state.conversations) if chat["messages"]]
    st.metric("Total Conversations", len(saved_chats))
    st.divider()
    if not saved_chats:
        st.info("No conversations yet. Start chatting with DocuMind AI.")
    for i, chat in reversed(saved_chats):
        with st.container(border=True):
            left, right = st.columns([3, 1])
            with left:
                st.subheader(chat["title"])
                st.caption(f'{len(chat["messages"])} messages')
            with right:
                st.button("Open", key=f"open_chat_{i}", on_click=open_conversation,
                          args=(i,), use_container_width=True)
    st.caption("Chat history is stored for this browser session only. Past answers retain their displayed sources, even if a PDF is removed.")

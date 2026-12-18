
import faiss
import numpy as np

from modules.embedding_engine import generate_embedding


# ==========================================
# CREATE FAISS VECTOR INDEX
# ==========================================

def build_vector_index(embeddings):
    """
    Create a FAISS index for cosine
    similarity search.
    """

    vectors = np.array(
        embeddings,
        dtype=np.float32,
        order="C",
        copy=True
    )

    # Validate embeddings
    if vectors.ndim != 2:
        raise ValueError(
            "Embeddings must be a 2D matrix."
        )

    if vectors.shape[0] == 0 or vectors.shape[1] == 0:
        raise ValueError(
            "No embeddings available."
        )

    if not np.isfinite(vectors).all():
        raise ValueError(
            "Embeddings contain invalid values."
        )

    if np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError(
            "Zero-length embedding detected."
        )

    dimensions = vectors.shape[1]

    # Normalize document vectors
    faiss.normalize_L2(vectors)

    # Create FAISS index
    index = faiss.IndexFlatIP(dimensions)

    # Store vectors
    index.add(vectors)

    if index.ntotal != vectors.shape[0]:
        raise RuntimeError(
            "Vector indexing failed."
        )

    return index


# ==========================================
# SEMANTIC SIMILARITY SEARCH
# ==========================================

def search_similar_chunks(
    question,
    index,
    chunks,
    top_k=3
):
    """
    Retrieve document chunks that are
    semantically relevant to a question.
    """

    # Validate question
    if not isinstance(question, str) or not question.strip():
        raise ValueError(
            "Question cannot be empty."
        )

    # Validate index
    if index is None or index.ntotal == 0:
        raise ValueError(
            "Vector index is empty."
        )

    if index.ntotal != len(chunks):
        raise ValueError(
            "Vector and chunk counts do not match."
        )

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(
            "Top K must be a positive integer."
        )

    # Generate question embedding
    query_vector = generate_embedding(
        question,
        is_query=True
    )

    # Convert to FAISS-compatible format
    query_vector = np.array(
        query_vector,
        dtype=np.float32
    ).reshape(1, -1)

    # Validate dimensions
    if query_vector.shape[1] != index.d:
        raise ValueError(
            "Query embedding dimensions do not match."
        )

    if not np.isfinite(query_vector).all():
        raise ValueError(
            "Invalid query embedding."
        )

    if np.linalg.norm(query_vector) == 0:
        raise ValueError(
            "Query embedding has zero length."
        )

    # Normalize query vector
    faiss.normalize_L2(query_vector)

    # Prevent requesting too many results
    top_k = min(top_k, index.ntotal)

    # Search FAISS index
    scores, indices = index.search(
        query_vector,
        top_k
    )

    results = []

    # Retrieve matching document chunks
    for rank, (score, chunk_index) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):

        if chunk_index < 0:
            continue

        chunk = chunks[int(chunk_index)]

        result = {
            **chunk,
            "rank": rank,
            "vector_id": int(chunk_index),
            "similarity_score": float(score)
        }

        results.append(result)

    return results


# ==========================================
# DOCUMENT-SCOPED INDEX (NO NEW EMBEDDINGS)
# ==========================================

def select_document_index(index, chunks, document=None):
    """Return an aligned FAISS index and chunks for one upload, or all.

    The app prefixes chunk_id with upload_index and the document hash.
    Both are used so identical or same-named uploads stay distinguishable.
    Reconstruct the already-normalized vectors in the original row order.
    Never silently fall back to the combined index for an invalid scope.
    """
    if index is None or index.ntotal == 0 or index.ntotal != len(chunks):
        raise ValueError("Vector index and chunks are not ready or aligned.")
    if document is None:
        return index, chunks

    upload_index = document["upload_index"]
    document_id = document["document_id"]
    prefix = f"{upload_index}_{document_id}_"
    positions = [i for i, chunk in enumerate(chunks)
                 if chunk.get("document_id") == document_id
                 and str(chunk.get("chunk_id", "")).startswith(prefix)]
    if not positions:
        raise ValueError("The selected document has no indexed chunks. Reprocess documents.")
    if len(positions) != document["total_chunks"]:
        raise ValueError("The selected document has incomplete indexed chunks. Reprocess documents.")
    if len(positions) == len(chunks):
        return index, chunks

    vectors = np.ascontiguousarray(
        np.stack([index.reconstruct(i) for i in positions]), dtype=np.float32
    )
    if vectors.shape != (len(positions), index.d) or not np.isfinite(vectors).all():
        raise ValueError("Could not reconstruct valid document vectors.")
    scoped_index = faiss.IndexFlatIP(index.d)
    scoped_index.add(vectors)
    scoped_chunks = [chunks[i] for i in positions]
    if scoped_index.ntotal != len(scoped_chunks):
        raise RuntimeError("Scoped index and chunk counts do not match.")
    return scoped_index, scoped_chunks

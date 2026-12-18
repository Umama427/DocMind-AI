
import re
from collections import OrderedDict
from hashlib import sha256
from threading import RLock

import numpy as np

from modules import embedding_engine
from modules.embedding_engine import generate_embedding


# ==========================================
# RERANKING CONFIGURATION
# ==========================================

SEMANTIC_WEIGHT = 0.65
KEYWORD_WEIGHT = 0.35



# ==========================================
# BOUNDED IN-MEMORY EVIDENCE EMBEDDING CACHE
# ==========================================

# Only evidence vectors are reused, never questions, answers or citations.
# Cache is local to this Python process. Restart or clear it after replacing
# the embedding model (including a replacement under the same model tag).
MAX_CACHED_EVIDENCE = 512
_evidence_cache = OrderedDict()
_cache_lock = RLock()
_cache_hits = 0
_cache_misses = 0


def clear_evidence_embedding_cache():
    """Remove cached evidence vectors and reset the counters."""
    global _cache_hits, _cache_misses
    with _cache_lock:
        _evidence_cache.clear()
        _cache_hits = 0
        _cache_misses = 0


def evidence_embedding_cache_info():
    """Return aggregate cache statistics without exposing document text."""
    with _cache_lock:
        return {
            "size": len(_evidence_cache),
            "max_size": MAX_CACHED_EVIDENCE,
            "hits": _cache_hits,
            "misses": _cache_misses,
        }


def _evidence_embedding(text, question_vector):
    """Reuse exact evidence vectors for the same embedding configuration."""
    global _cache_hits, _cache_misses
    key = (
        embedding_engine.OLLAMA_URL,
        embedding_engine.EMBEDDING_MODEL,
        sha256(text.encode("utf-8")).digest(),
    )
    expected_shape = np.asarray(question_vector).shape

    with _cache_lock:
        cached = _evidence_cache.get(key)
        if cached is not None:
            if cached.shape == expected_shape:
                _evidence_cache.move_to_end(key)
                _cache_hits += 1
                return cached
            # Do not reuse a vector with incompatible dimensions.
            del _evidence_cache[key]
        _cache_misses += 1

    # Avoid holding the cache lock while calling Ollama.
    vector = np.array(
        generate_embedding(text, is_query=False),
        dtype=np.float32,
        copy=True,
    )
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("Invalid embedding received.")
    if not np.isfinite(vector).all():
        raise ValueError("Embedding contains invalid values.")
    if vector.shape != expected_shape:
        raise ValueError("Embedding dimensions do not match.")

    # Keep cached arrays immutable. Evidence metadata is never cached.
    vector.setflags(write=False)
    with _cache_lock:
        _evidence_cache[key] = vector
        _evidence_cache.move_to_end(key)
        while len(_evidence_cache) > MAX_CACHED_EVIDENCE:
            _evidence_cache.popitem(last=False)
    return vector


# ==========================================
# COMMON WORDS TO IGNORE
# ==========================================

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "of", "in", "on", "at", "to", "for", "from",
    "and", "or", "with", "by", "as", "be", "been",
    "what", "which", "who", "when", "where", "how",
    "much", "many", "does", "do", "did", "it",
    "this", "that", "can", "could", "would",
    "should", "must", "i", "me", "my", "you",
    "your", "they", "their", "about"
}


# ==========================================
# EXTRACT IMPORTANT KEYWORDS
# ==========================================

def extract_keywords(text):

    words = re.findall(
        r"[a-z0-9]+",
        text.casefold()
    )

    return {
        word
        for word in words
        if word not in STOP_WORDS
    }


# ==========================================
# CALCULATE KEYWORD RELEVANCE
# ==========================================

def calculate_keyword_score(question, evidence):

    question_words = extract_keywords(question)

    evidence_words = extract_keywords(evidence)

    if not question_words:
        return 0.0

    matched_words = question_words.intersection(
        evidence_words
    )

    return len(matched_words) / len(question_words)


# ==========================================
# CALCULATE COSINE SIMILARITY
# ==========================================

def calculate_cosine_similarity(vector_a, vector_b):

    vector_a = np.asarray(
        vector_a,
        dtype=np.float32
    )

    vector_b = np.asarray(
        vector_b,
        dtype=np.float32
    )

    if vector_a.shape != vector_b.shape:
        raise ValueError(
            "Embedding dimensions do not match."
        )

    denominator = (
        np.linalg.norm(vector_a)
        * np.linalg.norm(vector_b)
    )

    if denominator == 0:
        return 0.0

    similarity = (
        np.dot(vector_a, vector_b)
        / denominator
    )

    return float(
        np.clip(similarity, -1.0, 1.0)
    )


# ==========================================
# HYBRID EVIDENCE RERANKING
# ==========================================

def rerank_evidence(
    question,
    candidates,
    top_k=8
):
    """
    Rank evidence candidates using semantic
    similarity and keyword relevance.

    Preserves original evidence metadata
    and adds relevance scores.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if not candidates:
        return []

    # Generate the question embedding once
    question_vector = generate_embedding(
        question,
        is_query=True
    )

    ranked_candidates = []

    # Avoid duplicate lookups within this question; reuse vectors across calls.
    embedding_cache = {}

    for candidate in candidates:

        text = candidate.get("text", "").strip()

        if not text:
            continue

        if text not in embedding_cache:

            embedding_cache[text] = _evidence_embedding(
                text,
                question_vector
            )

        evidence_vector = embedding_cache[text]

        semantic_score = calculate_cosine_similarity(
            question_vector,
            evidence_vector
        )

        # Convert cosine similarity into a 0-1 scale
        normalized_semantic = (
            semantic_score + 1.0
        ) / 2.0

        keyword_score = calculate_keyword_score(
            question,
            text
        )

        # Combine both relevance measurements
        hybrid_score = (
            SEMANTIC_WEIGHT * normalized_semantic
            + KEYWORD_WEIGHT * keyword_score
        )

        ranked_candidates.append({
            **candidate,

            "semantic_score": semantic_score,

            "keyword_score": keyword_score,

            "hybrid_score": hybrid_score
        })

    # Highest relevance first
    ranked_candidates.sort(
        key=lambda item: item["hybrid_score"],
        reverse=True
    )

    return ranked_candidates[:top_k]


import os
import requests
import numpy as np


# ==========================================
# OLLAMA CONFIGURATION
# ==========================================

OLLAMA_URL = "http://127.0.0.1:11434/api/embed"

EMBEDDING_MODEL = "nomic-embed-text"

# Small batches limit temporary memory use on low-RAM systems.
# Set DOCUMIND_EMBED_BATCH_SIZE=1 before launch for serial compatibility.
EMBED_BATCH_SIZE = int(os.environ.get("DOCUMIND_EMBED_BATCH_SIZE", "8"))
if not 1 <= EMBED_BATCH_SIZE <= 32:
    raise ValueError("DOCUMIND_EMBED_BATCH_SIZE must be between 1 and 32.")


# ==========================================
# GENERATE SINGLE EMBEDDING
# ==========================================

def generate_embedding(text, is_query=False):
    """
    Convert text into a numerical embedding
    using the local Ollama embedding model.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text cannot be empty.")

    # Select the appropriate search prefix
    prefix = (
        "search_query: "
        if is_query
        else "search_document: "
    )

    # Prepare API request
    payload = {
        "model": EMBEDDING_MODEL,
        "input": prefix + text.strip(),
        "truncate": False,
        "keep_alive": "2m"
    }

    try:

        # Send request to local Ollama
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=120
        )

        # Check for HTTP errors
        response.raise_for_status()

        # Extract embedding from response
        result = response.json()

        embedding = result["embeddings"][0]

        # Convert into NumPy array
        vector = np.array(
            embedding,
            dtype=np.float32
        )

        # Validate the generated embedding
        if vector.ndim != 1 or vector.size == 0:
            raise ValueError(
                "Invalid embedding received."
            )

        if not np.isfinite(vector).all():
            raise ValueError(
                "Embedding contains invalid values."
            )

        # Return numerical vector
        return vector

    except requests.exceptions.ConnectionError as error:

        raise RuntimeError(
            "Cannot connect to Ollama. "
            "Please make sure Ollama is running."
        ) from error

    except requests.exceptions.Timeout as error:

        raise RuntimeError(
            "Ollama embedding request timed out."
        ) from error

    except requests.exceptions.RequestException as error:

        raise RuntimeError(
            f"Ollama API error: {error}"
        ) from error

# ==========================================
# GENERATE EMBEDDINGS FOR ALL CHUNKS
# ==========================================

def generate_embedding_batch(texts):
    """Embed document texts in order; reject incomplete or invalid responses."""
    if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Every document text must be non-empty.")
    payload = {
        "model": EMBEDDING_MODEL,
        "input": ["search_document: " + t.strip() for t in texts],
        "truncate": False,
        "keep_alive": "2m",
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        vectors = np.asarray(data["embeddings"], dtype=np.float32)
        if (vectors.ndim != 2 or vectors.shape[0] != len(texts)
                or vectors.shape[1] == 0 or not np.isfinite(vectors).all()):
            raise ValueError("Invalid or incomplete embedding batch.")
        return vectors
    except requests.exceptions.ConnectionError as error:
        raise RuntimeError("Cannot connect to Ollama. Please make sure Ollama is running.") from error
    except requests.exceptions.Timeout as error:
        raise RuntimeError("Ollama embedding request timed out.") from error
    except requests.exceptions.RequestException as error:
        raise RuntimeError(f"Ollama API error: {error}") from error


def generate_chunk_embeddings(chunks):
    """Return one embedding per chunk in original order, with bounded batches."""
    if not chunks:
        raise ValueError("No text chunks provided.")
    texts = [chunk["text"] for chunk in chunks]
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Text cannot be empty.")
    if EMBED_BATCH_SIZE == 1:
        vectors = np.stack([generate_embedding(t, is_query=False) for t in texts])
    else:
        matrices = []
        for offset in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[offset:offset + EMBED_BATCH_SIZE]
            # Preserve the original single-text API for a final singleton.
            matrices.append(generate_embedding_batch(batch) if len(batch) > 1
                            else generate_embedding(batch[0], is_query=False)[None, :])
        vectors = np.concatenate(matrices, axis=0)
    if (vectors.ndim != 2 or vectors.shape[0] != len(chunks)
            or vectors.shape[1] == 0 or not np.isfinite(vectors).all()):
        raise ValueError("Invalid chunk embedding matrix.")
    return vectors.astype(np.float32, copy=False)

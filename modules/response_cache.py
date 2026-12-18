"""Bounded, session-local cache for completed document-grounded answers."""
from copy import deepcopy
import re

MAX_CACHE_ENTRIES = 32
CACHE_VERSION = 1


def make_cache_key(signature, document, question):
    """Do not normalize case, punctuation or internal whitespace."""
    if not signature or not isinstance(question, str) or not question.strip():
        raise ValueError("A processed document signature and question are required.")
    scope = None if document is None else (
        document["upload_index"], document["document_id"], document["filename"]
    )
    return CACHE_VERSION, tuple(signature), scope, question.strip()


def get_cached_response(cache, key):
    """Return an isolated copy and promote the entry to most recently used."""
    if key not in cache:
        return None
    response = cache.pop(key)
    cache[key] = response
    return deepcopy(response)


def store_cached_response(cache, key, response, max_entries=MAX_CACHE_ENTRIES):
    """Only retain answered results with valid-looking cited source IDs.

    This is not a new semantic verification check: the backend must already
    have accepted the answer. Refusals, partial answers and errors are retried.
    """
    if type(max_entries) is not int or max_entries < 1:
        raise ValueError("Cache size must be a positive integer.")
    if response.get("status") != "answered" or response.get("cache_hit"):
        return False
    content = response.get("content")
    sources = response.get("sources")
    if not isinstance(content, str) or not sources:
        return False
    cited = set(re.findall(r"\[(S\d+)\]", content))
    valid = {source.get("source_id") for source in sources}
    if not cited or not cited.issubset(valid):
        return False
    cache.pop(key, None)
    cache[key] = deepcopy(response)
    while len(cache) > max_entries:
        del cache[next(iter(cache))]
    return True

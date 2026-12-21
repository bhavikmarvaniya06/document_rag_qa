from functools import lru_cache
from hashlib import sha256
import os
from threading import Lock
from typing import List, Dict, Tuple

import numpy as np

_embedding_model = None
_embedding_model_lock = Lock()
EMBEDDING_BATCH_SIZE = 16
EMBEDDING_DIM = 384
USE_LIGHTWEIGHT_EMBEDDINGS = (
    os.getenv("EMBEDDING_BACKEND", "").lower() == "hash"
    or os.getenv("RENDER") == "true"
)


def get_embedding_model():
    global _embedding_model

    if USE_LIGHTWEIGHT_EMBEDDINGS:
        return None

    if _embedding_model is None:
        with _embedding_model_lock:
            if _embedding_model is None:
                from sentence_transformers import SentenceTransformer
                _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    return _embedding_model


def hash_embedding(text: str) -> np.ndarray:
    vector = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    words = [
        word
        for word in str(text).lower().split()
        if word
    ]

    features = words + [
        f"{words[index]}_{words[index + 1]}"
        for index in range(len(words) - 1)
    ]

    for feature in features:
        digest = sha256(feature.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % EMBEDDING_DIM
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign

    norm = float(np.linalg.norm(vector))
    if norm:
        vector /= norm

    return vector


def embed_chunks(chunks: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """
    Adds an 'embedding' vector to each chunk dict.

    Input:  [{"page": 1, "chunk_id": 0, "text": "..."}, ...]
    Output chunks temporarily contain float32 embedding arrays for indexing.
    """
    model = get_embedding_model()

    for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[start:start + EMBEDDING_BATCH_SIZE]
        texts = [str(chunk["text"]) for chunk in batch]

        if model is None:
            embeddings = [hash_embedding(text) for text in texts]
        else:
            embeddings = model.encode(
                texts,
                batch_size=EMBEDDING_BATCH_SIZE,
                convert_to_numpy=True,
                show_progress_bar=False
            )

        for chunk, embedding_vector in zip(batch, embeddings):
            chunk["embedding"] = np.asarray(
                embedding_vector,
                dtype=np.float32
            )

    return chunks


@lru_cache(maxsize=64)
def _cached_query_embedding(query_text: str) -> Tuple[float, ...]:
    model = get_embedding_model()

    if model is None:
        embedding = hash_embedding(query_text)
    else:
        embedding = model.encode(
            query_text,
            convert_to_numpy=True,
            show_progress_bar=False
        )

    return tuple(float(value) for value in embedding)


def embed_query(query_text: str) -> List[float]:
    """
    Embeds a single user question the same way chunks were embedded.
    Must use the SAME model as embed_chunks — otherwise the question's
    vector and the chunks' vectors won't live in the same space, and
    similarity comparison becomes meaningless.
    """
    return list(_cached_query_embedding(query_text))
from functools import lru_cache
from typing import List, Dict, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

_embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
EMBEDDING_BATCH_SIZE = 16


def embed_chunks(chunks: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """
    Adds an 'embedding' vector to each chunk dict.

    Input:  [{"page": 1, "chunk_id": 0, "text": "..."}, ...]
    Output chunks temporarily contain float32 embedding arrays for indexing.
    """
    for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[start:start + EMBEDDING_BATCH_SIZE]
        texts = [chunk["text"] for chunk in batch]
        embeddings = _embedding_model.encode(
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
    return tuple(
        float(value)
        for value in _embedding_model.encode(query_text)
    )


def embed_query(query_text: str) -> List[float]:
    """
    Embeds a single user question the same way chunks were embedded.
    Must use the SAME model as embed_chunks — otherwise the question's
    vector and the chunks' vectors won't live in the same space, and
    similarity comparison becomes meaningless.
    """
    return list(_cached_query_embedding(query_text))
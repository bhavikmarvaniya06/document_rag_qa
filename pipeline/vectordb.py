import faiss
import numpy as np
from typing import List, Dict, Tuple


class VectorDB:
    def __init__(self, embedding_dim: int = 384):
        self.index = faiss.IndexFlatL2(embedding_dim)

        self.chunk_lookup: List[Dict[str, object]] = []

    def add_chunks(self, chunks: List[Dict[str, object]]) -> None:
        """
        Adds embedded chunks to the FAISS index, keeping chunk_lookup
        in the exact same order so positions stay aligned.
        """
        batch_size = 16
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            vectors = np.asarray(
                [chunk["embedding"] for chunk in batch],
                dtype=np.float32
            )
            self.index.add(vectors)
            self.chunk_lookup.extend(batch)

            for chunk in batch:
                del chunk["embedding"]

    def search(self, query_embedding: List[float], top_k: int = 10) -> List[Dict[str, object]]:
        """
        Finds the top_k most similar chunks to a query embedding.
        Returns the actual chunk dicts, not raw FAISS positions.
        """
        if top_k <= 0 or self.index.ntotal == 0:
            return []

        query_vector = np.array([query_embedding], dtype="float32")

        _, indices = self.index.search(
            query_vector,
            min(top_k, self.index.ntotal)
        )

        results = []
        for position in indices[0]:
            results.append(self.chunk_lookup[position])

        return results

    def get_all_chunks(self) -> List[Dict[str, object]]:
            """
            Returns every chunk currently indexed, bypassing similarity search
            entirely. Used for broad/summary-style questions where top-k
            retrieval wouldn't capture enough of the document.
            """
            return self.chunk_lookup

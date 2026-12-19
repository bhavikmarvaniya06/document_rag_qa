
from typing import TypedDict, Optional, List, Dict, Tuple
import time

from langgraph.graph import StateGraph, END

from pipeline.question_classifier import is_broad_question
from pipeline.embedder import embed_query
from pipeline.generator import generate_answer


# Keep context bounded for both focused and document-wide questions.
NORMAL_QUESTION_TOP_K = 3
BROAD_QUESTION_TOP_K = 10


class RAGState(TypedDict):
    question: str
    current_query: str
    history: List[Tuple[str, str]]
    is_broad: Optional[bool]
    context_chunks: Optional[List[Dict]]
    answer: Optional[str]
    provider: Optional[str]
    retrieval_attempts: int


def build_rag_graph(vector_db):

    def classify_question(state: RAGState) -> dict:
        return {
            "is_broad": is_broad_question(state["current_query"])
        }

    def retrieve_narrow(state: RAGState) -> dict:
        start = time.perf_counter()

        query_embedding = embed_query(
            state["current_query"]
        )

        chunks = vector_db.search(
            query_embedding,
            top_k=NORMAL_QUESTION_TOP_K
        )

        elapsed = time.perf_counter() - start

        print(
            f"[PERFORMANCE] Retrieval: {elapsed:.3f}s | "
            f"Chunks: {len(chunks)}"
        )

        return {
            "context_chunks": chunks,
            "retrieval_attempts": (
                state.get("retrieval_attempts", 0) + 1
            )
        }

    def retrieve_broad(state: RAGState) -> dict:
        start = time.perf_counter()

        query_embedding = embed_query(state["current_query"])

        chunks = vector_db.search(
            query_embedding,
            top_k=BROAD_QUESTION_TOP_K
        )

        elapsed = time.perf_counter() - start

        print(
            f"[PERFORMANCE] Broad retrieval: {elapsed:.3f}s | "
            f"Chunks: {len(chunks)}"
        )

        return {
            "context_chunks": chunks
        }

    def generate(state: RAGState) -> dict:
        answer, provider = generate_answer(
            state["context_chunks"] or [],
            state["question"],
            state.get("history") or []
        )

        return {
            "answer": answer,
            "provider": provider
        }

    def route_after_classify(state: RAGState) -> str:
        if state["is_broad"]:
            return "retrieve_broad"

        return "retrieve_narrow"

    graph = StateGraph(RAGState)

    graph.add_node("classify_question", classify_question)
    graph.add_node("retrieve_narrow", retrieve_narrow)
    graph.add_node("retrieve_broad", retrieve_broad)
    graph.add_node("generate", generate)

    graph.set_entry_point("classify_question")

    graph.add_conditional_edges(
        "classify_question",
        route_after_classify,
        {
            "retrieve_narrow": "retrieve_narrow",
            "retrieve_broad": "retrieve_broad"
        }
    )

    graph.add_edge("retrieve_narrow", "generate")
    graph.add_edge("retrieve_broad", "generate")
    graph.add_edge("generate", END)

    return graph.compile()

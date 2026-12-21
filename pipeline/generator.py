
import logging
import os
import re
import time
from typing import List, Dict, Tuple, Optional

from google import genai
from google.genai import types
from groq import Groq


logger = logging.getLogger(__name__)
PROVIDER_TIMEOUT_SECONDS = 30

SYSTEM_INSTRUCTION = (
    "Answer from the document excerpts only. Be direct and concise, cite "
    "page numbers, and say when the excerpts do not contain the answer. "
    "Use recent conversation only to resolve follow-up references."
)

_gemini_client = genai.Client(
    http_options=types.HttpOptions(
        timeout=PROVIDER_TIMEOUT_SECONDS * 1000,
        retryOptions=types.HttpRetryOptions(attempts=1)
    )
)
_groq_client = Groq(
    timeout=PROVIDER_TIMEOUT_SECONDS,
    max_retries=0
)

# Keep the currently configured models; they can be changed through .env.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

MAX_OUTPUT_TOKENS = 400


def build_context(retrieved_chunks: List[Dict]) -> str:
    parts = []

    for chunk in retrieved_chunks or []:
        text = str(chunk.get("text", "")).strip()
        page = chunk.get("page", "?")

        if text:
            parts.append(f"[Page {page}] {text}")

    return "\n\n".join(parts)


def build_history(
    conversation_history: Optional[List[Tuple[str, str]]],
    question: str
) -> str:
    """
    Include the latest exchange only when the question refers to it.
    """
    history = conversation_history or []

    if not history:
        return ""

    normalized_question = question.lower().strip()
    follow_up_starts = (
        "why", "how so", "how does it work", "tell me more", "explain more",
        "continue", "go on", "elaborate", "what about", "what else",
        "anything else", "give me more", "more details", "more detail",
        "in detail", "with example", "give example", "give an example",
        "give me an example", "show example", "show me an example",
        "another example", "one more example", "how do you",
        "can you explain", "can you elaborate"
    )
    refers_to_previous_turn = re.search(
        r"\b(it|they|them|this|that|these|those|above|previous)\b",
        normalized_question
    )

    if not refers_to_previous_turn and not normalized_question.startswith(follow_up_starts):
        return ""

    question, answer = history[-1]

    return (
        f"Previous question: {str(question)[:200]}\n"
        f"Previous answer: {str(answer)[:300]}"
    )


def build_prompt(context: str, question: str, history: str) -> str:
    prompt = ""

    if history:
        prompt += f"Recent conversation:\n{history}\n\n"

    prompt += (
        f"Document excerpts:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Give the most useful concise answer. Cite page numbers."
    )

    return prompt


def call_gemini(prompt: str) -> str:
    """
    Stream Gemini output internally and combine the text.
    This reduces waiting for the complete response on the provider side,
    but the existing Flask JSON route still returns the final answer at once.
    """
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.2,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        thinking_config=types.ThinkingConfig(
            thinking_level="low"
        )
    )

    pieces = []

    stream = _gemini_client.models.generate_content_stream(
        model=GEMINI_MODEL,
        contents=prompt,
        config=config
    )

    for chunk in stream:
        if getattr(chunk, "text", None):
            pieces.append(chunk.text)

    answer = "".join(pieces).strip()

    if not answer:
        raise RuntimeError("Gemini returned an empty answer.")

    return answer


def call_groq(prompt: str) -> str:
    response = _groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_INSTRUCTION
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_tokens=MAX_OUTPUT_TOKENS
    )

    answer = response.choices[0].message.content

    if not answer:
        raise RuntimeError("Groq returned an empty answer.")

    return answer.strip()


def generate_answer(
    retrieved_chunks: List[Dict[str, object]],
    question: str,
    conversation_history: Optional[List[Tuple[str, str]]] = None
) -> Tuple[str, str]:

    total_start = time.perf_counter()

    context = build_context(retrieved_chunks)
    history = build_history(conversation_history, question)

    prompt = build_prompt(
        context,
        question,
        history
    )

    print(
        f"[PERFORMANCE] Context chunks: {len(retrieved_chunks or [])}, "
        f"prompt characters: {len(prompt)}"
    )

    try:
        llm_start = time.perf_counter()

        answer = call_gemini(prompt)

        llm_time = time.perf_counter() - llm_start
        total_time = time.perf_counter() - total_start

        print(
            f"[PERFORMANCE] Provider: Gemini | "
            f"LLM: {llm_time:.2f}s | Total: {total_time:.2f}s"
        )

        return answer, "Gemini"

    except MemoryError:
        raise
    except Exception:
        logger.exception("Gemini generation failed; trying Groq fallback.")

    # Fallback provider
    try:
        llm_start = time.perf_counter()

        answer = call_groq(prompt)

        llm_time = time.perf_counter() - llm_start
        total_time = time.perf_counter() - total_start

        print(
            f"[PERFORMANCE] Provider: Groq | "
            f"LLM: {llm_time:.2f}s | Total: {total_time:.2f}s"
        )

        return answer, "Groq"

    except MemoryError:
        raise
    except Exception as groq_error:
        raise RuntimeError(
            "Both Gemini and Groq providers failed. "
            "Please try again shortly."
        ) from groq_error

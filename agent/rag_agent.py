"""LangGraph chemistry RAG agent with agentic and self-reflective retrieval."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Optional, TypedDict

from dotenv import load_dotenv
from groq import Groq
from langgraph.graph import END, START, StateGraph
from langsmith import traceable
from sentence_transformers import CrossEncoder

from agent import tools as rag_tools
from agent.prompts import (
    GENERATOR_PROMPT,
    QUERY_CLASSIFIER_PROMPT,
    QUERY_EXPANDER_PROMPT,
    QUERY_REFINER_PROMPT,
    RELEVANCE_GRADER_PROMPT,
)
from database.neon_client import get_connection_pool
from ingestion.embedder import ChemistryEmbedder


load_dotenv(".env")
os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGCHAIN_TRACING_V2", "true")
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "chemistry-rag")

logger = logging.getLogger(__name__)

FAST_MODEL = "llama-3.1-8b-instant"
GENERATOR_MODEL = "llama-3.3-70b-versatile"

_pool = None
_groq_client: Groq | None = None
_embedder: ChemistryEmbedder | None = None
_reranker_model: CrossEncoder | None = None


class AgentState(TypedDict):
    """State carried through the chemistry RAG LangGraph."""

    query: str
    query_type: str
    expanded_queries: list[str]
    retrieved_chunks: list[dict]
    reranked_chunks: list[dict]
    context_with_parents: list[dict]
    answer: str
    relevance_score: int
    retry_count: int
    compound_id: Optional[str]
    target_file_type: Optional[str]
    input_smiles: Optional[str]


async def _get_pool() -> Any:
    global _pool
    if _pool is None:
        logger.info("Initializing asyncpg pool for RAG agent")
        _pool = await get_connection_pool()
    return _pool


def _get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set in the environment")
        _groq_client = Groq(api_key=api_key)
    return _groq_client


def _get_embedder() -> ChemistryEmbedder:
    global _embedder
    if _embedder is None:
        logger.info("Loading chemistry embedder for RAG agent")
        _embedder = ChemistryEmbedder()
    return _embedder


def _get_reranker_model() -> CrossEncoder:
    global _reranker_model
    if _reranker_model is None:
        logger.info("Loading CrossEncoder reranker")
        _reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker_model


async def _call_groq(
    model: str,
    system_prompt: str,
    user_message: str,
    max_tokens: int = 512,
    temperature: float = 0,
) -> str:
    client = _get_groq_client()
    response = await asyncio.to_thread(
        client.chat.completions.create,
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return str(response.choices[0].message.content or "").strip()


def _safe_query_type(value: str) -> str:
    query_type = value.strip().lower()
    if query_type not in {"natural_language", "structural_similarity", "cross_file"}:
        return "natural_language"
    return query_type


def _parse_expanded_queries(content: str, fallback_query: str) -> list[str]:
    try:
        parsed = json.loads(content)
        if isinstance(parsed, list):
            queries = [str(item).strip() for item in parsed if str(item).strip()]
            if len(queries) >= 3:
                return queries[:3]
    except json.JSONDecodeError:
        pass

    queries = [
        line.strip().lstrip("-*0123456789. )")
        for line in content.splitlines()
        if line.strip()
    ]
    if len(queries) >= 3:
        return queries[:3]

    return [
        f"{fallback_query} compound names synonyms identifiers",
        f"{fallback_query} formula composition chemical identifiers",
        f"{fallback_query} molecular properties structure reactivity",
    ]


def _dedupe_chunks(chunks: list[dict], limit: int = 20) -> list[dict]:
    deduped: dict[str, dict] = {}
    for chunk in chunks:
        chunk_id = str(chunk.get("id") or chunk.get("chunk_id") or id(chunk))
        score = float(
            chunk.get("similarity")
            or chunk.get("rerank_score")
            or chunk.get("tanimoto")
            or 0.0
        )
        previous = deduped.get(chunk_id)
        previous_score = float(
            previous.get("similarity")
            or previous.get("rerank_score")
            or previous.get("tanimoto")
            or 0.0
        ) if previous else -1.0
        if previous is None or score > previous_score:
            deduped[chunk_id] = chunk
    return sorted(
        deduped.values(),
        key=lambda item: float(
            item.get("similarity")
            or item.get("rerank_score")
            or item.get("tanimoto")
            or 0.0
        ),
        reverse=True,
    )[:limit]


def _context_text(context_items: list[dict]) -> str:
    parts = []
    for index, item in enumerate(context_items, start=1):
        filename = item.get("filename") or item.get("document_id") or "unknown document"
        if item.get("chunks"):
            grouped_chunks = "\n".join(
                f"- {chunk.get('filename', filename)} "
                f"({chunk.get('chunk_type', 'chunk')}): {chunk.get('content', '')}"
                for chunk in item["chunks"]
            )
            parts.append(
                "\n".join(
                    [
                        f"[Context {index}]",
                        f"file_type: {item.get('file_type', 'unknown')}",
                        grouped_chunks,
                    ]
                )
            )
            continue

        if not item.get("content") and item.get("compound_name"):
            parts.append(
                "\n".join(
                    [
                        f"[Context {index}]",
                        f"compound_id: {item.get('compound_id', '')}",
                        f"compound_name: {item.get('compound_name', '')}",
                        f"tanimoto: {item.get('tanimoto', '')}",
                    ]
                )
            )
            continue

        child_content = item.get("child_content") or item.get("content") or ""
        parent_content = item.get("parent_content") or ""
        parts.append(
            "\n".join(
                [
                    f"[Context {index}]",
                    f"filename: {filename}",
                    f"child_chunk: {child_content}",
                    f"parent_context: {parent_content}",
                ]
            )
        )
    return "\n\n---\n\n".join(parts)


def _route_after_reflection(state: AgentState) -> str:
    if (
        state.get("relevance_score", 0) < 3
        and 0 < state.get("retry_count", 0) <= 2
        and state.get("expanded_queries") == []
    ):
        return "query_expander"
    return END


@traceable
async def query_classifier(state: AgentState) -> AgentState:
    """Classify the user query into the retrieval path the graph should use."""
    logger.info("Classifying query")
    content = await _call_groq(
        model=FAST_MODEL,
        system_prompt=QUERY_CLASSIFIER_PROMPT,
        user_message=state["query"],
        max_tokens=20,
        temperature=0,
    )
    state["query_type"] = _safe_query_type(content)
    return state


@traceable
async def query_expander(state: AgentState) -> AgentState:
    """Expand the current query into name, formula, and property variants."""
    logger.info("Expanding query")
    content = await _call_groq(
        model=FAST_MODEL,
        system_prompt=QUERY_EXPANDER_PROMPT,
        user_message=state["query"],
        max_tokens=220,
        temperature=0,
    )
    state["expanded_queries"] = _parse_expanded_queries(content, state["query"])
    return state


@traceable
async def retriever(state: AgentState) -> AgentState:
    """Run the retrieval tool selected by the query classifier."""
    logger.info("Retrieving chunks for query type %s", state["query_type"])
    pool = await _get_pool()
    embedder = _get_embedder()
    query_type = state["query_type"]

    if query_type == "structural_similarity":
        smiles = state.get("input_smiles") or state["query"]
        state["retrieved_chunks"] = await rag_tools.structural_similarity_search(
            pool=pool,
            embedder=embedder,
            smiles=smiles,
            top_k=10,
        )
        return state

    if query_type == "cross_file":
        compound_id = state.get("compound_id")
        target_file_type = state.get("target_file_type")
        if not compound_id or not target_file_type:
            state["retrieved_chunks"] = []
            state["answer"] = (
                "Cross-file lookup requires compound_id and target_file_type."
            )
            return state

        state["retrieved_chunks"] = await rag_tools.cross_file_lookup(
            pool=pool,
            compound_id=compound_id,
            target_file_type=target_file_type,
        )
        return state

    search_queries = state.get("expanded_queries") or [state["query"]]
    result_sets = await asyncio.gather(
        *[
            rag_tools.semantic_search(
                pool=pool,
                embedder=embedder,
                query=query,
                compound_id=state.get("compound_id"),
                limit=20,
            )
            for query in search_queries
        ]
    )
    state["retrieved_chunks"] = _dedupe_chunks(
        [chunk for results in result_sets for chunk in results],
        limit=20,
    )
    return state


@traceable
async def reranker(state: AgentState) -> AgentState:
    """Rerank retrieved chunks with a CrossEncoder when chunks have text content."""
    logger.info("Reranking retrieved chunks")
    chunks = state.get("retrieved_chunks", [])
    text_chunks = [chunk for chunk in chunks if chunk.get("content")]
    if not text_chunks:
        state["reranked_chunks"] = chunks[:5]
        return state

    state["reranked_chunks"] = await rag_tools.rerank(
        query=state["query"],
        chunks=text_chunks,
        reranker_model=_get_reranker_model(),
        top_n=5,
    )
    return state


@traceable
async def context_expander(state: AgentState) -> AgentState:
    """Attach parent chunk context to reranked child chunks when available."""
    logger.info("Expanding parent context for reranked chunks")
    pool = await _get_pool()
    context_items = []

    for chunk in state.get("reranked_chunks", []):
        parent_context = {}
        chunk_id = chunk.get("id") or chunk.get("chunk_id")
        if chunk.get("parent_id") and chunk_id:
            parent_context = await rag_tools.retrieve_parent_chunk(pool, str(chunk_id))

        context_items.append(
            {
                **chunk,
                "child_content": chunk.get("content", ""),
                "parent_content": parent_context.get("content", ""),
                "parent_metadata": parent_context.get("metadata", {}),
            }
        )

    state["context_with_parents"] = context_items
    return state


@traceable
async def generator(state: AgentState) -> AgentState:
    """Generate a final answer from reranked chunks and parent context."""
    logger.info("Generating answer")
    if state.get("answer") and not state.get("retrieved_chunks"):
        return state

    context = _context_text(state.get("context_with_parents", []))
    if not context:
        state["answer"] = "I could not find relevant context for this query."
        return state

    user_message = f"Question: {state['query']}\n\nContext:\n{context}"
    state["answer"] = await _call_groq(
        model=GENERATOR_MODEL,
        system_prompt=GENERATOR_PROMPT,
        user_message=user_message,
        max_tokens=900,
        temperature=0,
    )
    return state


@traceable
async def self_reflector(state: AgentState) -> AgentState:
    """Grade answer relevance and refine the query before a bounded retry."""
    logger.info("Running self-reflection")
    context = _context_text(state.get("context_with_parents", []))
    grading_message = (
        f"Query: {state['query']}\n\n"
        f"Answer: {state.get('answer', '')}\n\n"
        f"Retrieved context:\n{context}"
    )
    content = await _call_groq(
        model=FAST_MODEL,
        system_prompt=RELEVANCE_GRADER_PROMPT,
        user_message=grading_message,
        max_tokens=8,
        temperature=0,
    )

    try:
        score = int(content.strip()[0])
    except (IndexError, ValueError):
        score = 3

    state["relevance_score"] = max(1, min(5, score))
    if state["relevance_score"] < 3 and state["retry_count"] < 2:
        logger.info("Low relevance score; refining query")
        refined_query = await _call_groq(
            model=FAST_MODEL,
            system_prompt=QUERY_REFINER_PROMPT,
            user_message=state["query"],
            max_tokens=100,
            temperature=0,
        )
        if refined_query:
            state["query"] = refined_query
        state["expanded_queries"] = []
        state["retrieved_chunks"] = []
        state["reranked_chunks"] = []
        state["context_with_parents"] = []
        state["answer"] = ""
        state["retry_count"] += 1

    return state


graph = StateGraph(AgentState)
graph.add_node("query_classifier", query_classifier)
graph.add_node("query_expander", query_expander)
graph.add_node("retriever", retriever)
graph.add_node("reranker", reranker)
graph.add_node("context_expander", context_expander)
graph.add_node("generator", generator)
graph.add_node("self_reflector", self_reflector)

graph.add_edge(START, "query_classifier")
graph.add_edge("query_classifier", "query_expander")
graph.add_edge("query_expander", "retriever")
graph.add_edge("retriever", "reranker")
graph.add_edge("reranker", "context_expander")
graph.add_edge("context_expander", "generator")
graph.add_edge("generator", "self_reflector")
graph.add_conditional_edges(
    "self_reflector",
    _route_after_reflection,
    {
        "query_expander": "query_expander",
        END: END,
    },
)

app = graph.compile()


async def run_query(
    query: str,
    compound_id: str | None = None,
    target_file_type: str | None = None,
    input_smiles: str | None = None,
) -> dict:
    """Run a query through the compiled LangGraph RAG agent."""
    initial_state: AgentState = {
        "query": query,
        "query_type": "",
        "expanded_queries": [],
        "retrieved_chunks": [],
        "reranked_chunks": [],
        "context_with_parents": [],
        "answer": "",
        "relevance_score": 0,
        "retry_count": 0,
        "compound_id": compound_id,
        "target_file_type": target_file_type,
        "input_smiles": input_smiles,
    }
    final_state = await app.ainvoke(initial_state)
    return dict(final_state)

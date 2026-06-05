"""Async retrieval tools for the chemistry RAG agent."""

from __future__ import annotations

import asyncio
import json
import os
from collections import defaultdict
from typing import Any
from uuid import UUID

import asyncpg
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

from database import neon_client
from ingestion.embedder import compute_tanimoto


load_dotenv()

GROQ_MODEL = "llama-3.1-8b-instant"


def _groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set in the environment")
    return Groq(api_key=api_key)


def _fallback_query_variants(query: str) -> list[str]:
    return [
        f"{query} compound name identifiers synonyms",
        f"{query} chemical formula composition stoichiometry",
        f"{query} chemical properties structure reactivity",
    ]


def _parse_query_variants(text: str, original_query: str) -> list[str]:
    variants = []
    for line in text.splitlines():
        cleaned = line.strip().lstrip("-*0123456789. )")
        if cleaned:
            variants.append(cleaned)
    variants = variants[:3]
    while len(variants) < 3:
        variants.append(_fallback_query_variants(original_query)[len(variants)])
    return variants


async def _expand_query_variants(query: str) -> list[str]:
    prompt = (
        "Generate exactly 3 chemistry search query variants for the query below.\n"
        "Variant 1 must be name-based, focusing on compound names, synonyms, "
        "and identifiers.\n"
        "Variant 2 must be formula-based, focusing on chemical formula, "
        "composition, and stoichiometry.\n"
        "Variant 3 must be property-based, focusing on structure, properties, "
        "reactivity, and measurements.\n"
        "Return only the three variants, one per line, without numbering.\n\n"
        f"Query: {query}"
    )

    try:
        client = _groq_client()
        response = await asyncio.to_thread(
            client.chat.completions.create,
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=180,
            temperature=0,
        )
        content = response.choices[0].message.content or ""
        return _parse_query_variants(content, query)
    except Exception:
        return _fallback_query_variants(query)


def _result_id(result: dict[str, Any]) -> str:
    return str(result.get("id") or result.get("chunk_id"))


def _json_metadata(metadata: Any) -> dict[str, Any]:
    if metadata is None:
        return {}
    if isinstance(metadata, dict):
        return metadata
    if isinstance(metadata, str):
        return json.loads(metadata)
    return dict(metadata)


def _smiles_fingerprint(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles}")

    fingerprint = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    array = np.zeros((2048,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fingerprint, array)
    return array


async def _compound_names_by_id(
    pool: asyncpg.Pool,
    compound_ids: list[Any],
) -> dict[Any, str]:
    if not compound_ids:
        return {}

    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, name
            FROM compounds
            WHERE id = ANY($1::uuid[])
            """,
            compound_ids,
        )
    return {row["id"]: row["name"] for row in rows}


async def semantic_search(
    pool: asyncpg.Pool,
    embedder: Any,
    query: str,
    compound_id: str | UUID | None = None,
    file_type: str | None = None,
    limit: int = 20,
) -> list[dict]:
    """Expand a query, search all variants in parallel, and deduplicate chunks."""
    query_variants = await _expand_query_variants(query)
    embeddings = embedder.embed_text_bge(query_variants)
    normalized_compound_id = UUID(str(compound_id)) if compound_id else None

    search_tasks = [
        neon_client.semantic_search(
            pool=pool,
            query_embedding=embedding,
            compound_id=normalized_compound_id,
            file_type=file_type,
            limit=limit,
        )
        for embedding in embeddings
    ]
    result_sets = await asyncio.gather(*search_tasks)

    deduped: dict[str, dict] = {}
    for results in result_sets:
        for result in results:
            chunk_id = _result_id(result)
            similarity = float(result.get("similarity") or 0.0)
            if chunk_id not in deduped or similarity > float(
                deduped[chunk_id].get("similarity") or 0.0
            ):
                deduped[chunk_id] = result

    return sorted(
        deduped.values(),
        key=lambda result: float(result.get("similarity") or 0.0),
        reverse=True,
    )[:limit]


async def structural_similarity_search(
    pool: asyncpg.Pool,
    embedder: Any,
    smiles: str,
    top_k: int = 10,
) -> list[dict]:
    """Search compounds by Morgan fingerprint Tanimoto similarity."""
    _ = embedder
    query_fingerprint = _smiles_fingerprint(smiles)
    stored_fingerprints = await neon_client.get_all_fingerprints(pool)

    scored = [
        {
            "compound_id": row["compound_id"],
            "tanimoto": compute_tanimoto(query_fingerprint, row["fingerprint"]),
        }
        for row in stored_fingerprints
    ]
    scored.sort(key=lambda result: result["tanimoto"], reverse=True)
    top_results = scored[:top_k]

    names_by_id = await _compound_names_by_id(
        pool,
        [result["compound_id"] for result in top_results],
    )
    for result in top_results:
        result["compound_name"] = names_by_id.get(result["compound_id"], "")

    return top_results


async def cross_file_lookup(
    pool: asyncpg.Pool,
    compound_id: str,
    target_file_type: str,
) -> list[dict]:
    """Retrieve chunks for a compound from another file type and group them."""
    rows = await neon_client.cross_file_lookup(
        pool=pool,
        compound_id=UUID(str(compound_id)),
        target_file_type=target_file_type,
    )

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[target_file_type].append(
            {
                "content": row["content"],
                "filename": row["filename"],
                "chunk_type": row["chunk_type"],
            }
        )

    return [
        {
            "file_type": file_type,
            "chunks": chunks,
        }
        for file_type, chunks in grouped.items()
    ]


async def rerank(
    query: str,
    chunks: list[dict],
    reranker_model: Any,
    top_n: int = 5,
) -> list[dict]:
    """Rerank candidate chunks with a CrossEncoder and return the top results."""
    if not chunks:
        return []

    pairs = [[query, str(chunk.get("content") or "")] for chunk in chunks]
    scores = await asyncio.to_thread(reranker_model.predict, pairs)

    reranked = []
    for chunk, score in zip(chunks, scores):
        updated_chunk = dict(chunk)
        updated_chunk["rerank_score"] = float(score)
        reranked.append(updated_chunk)

    return sorted(
        reranked,
        key=lambda chunk: chunk["rerank_score"],
        reverse=True,
    )[:top_n]


async def retrieve_parent_chunk(pool: asyncpg.Pool, chunk_id: str) -> dict:
    """Return a chunk's parent chunk, or the chunk itself when no parent exists."""
    async with pool.acquire() as conn:
        chunk = await conn.fetchrow(
            """
            SELECT id, content, metadata, parent_id
            FROM chunks
            WHERE id = $1
            """,
            UUID(str(chunk_id)),
        )

    if chunk is None:
        return {}

    parent_id = chunk["parent_id"]
    if parent_id is None:
        return {
            "id": chunk["id"],
            "content": chunk["content"],
            "metadata": _json_metadata(chunk["metadata"]),
        }

    parent_chunk = await neon_client.get_parent_chunk(pool, parent_id)
    if parent_chunk:
        return parent_chunk

    return {
        "id": chunk["id"],
        "content": chunk["content"],
        "metadata": _json_metadata(chunk["metadata"]),
    }

"""Async Neon/Postgres client helpers for the chemistry RAG project."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

import asyncpg
import numpy as np
from dotenv import load_dotenv
from os import getenv


load_dotenv()


def _vector_literal(values: list[float], expected_length: int | None = None) -> str:
    if expected_length is not None and len(values) != expected_length:
        raise ValueError(f"Expected vector length {expected_length}, got {len(values)}")
    return "[" + ",".join(str(float(value)) for value in values) + "]"


def _metadata_json(metadata: dict[str, Any] | None) -> str:
    return json.dumps(metadata or {})


def _decode_metadata(metadata: Any) -> dict[str, Any]:
    if metadata is None:
        return {}
    if isinstance(metadata, dict):
        return metadata
    if isinstance(metadata, str):
        return json.loads(metadata)
    return dict(metadata)


def _fingerprint_literal(fingerprint_bits: np.ndarray) -> str:
    bits = np.asarray(fingerprint_bits).astype(int).flatten()
    if bits.size != 2048:
        raise ValueError(f"Expected 2048 fingerprint bits, got {bits.size}")
    if not np.isin(bits, [0, 1]).all():
        raise ValueError("fingerprint_bits must contain only 0s and 1s")
    return "".join(str(bit) for bit in bits)


def _fingerprint_array(fingerprint: str) -> np.ndarray:
    return np.fromiter((int(bit) for bit in fingerprint), dtype=np.int8)


async def get_connection_pool() -> asyncpg.Pool:
    """Create and return an asyncpg connection pool using DATABASE_URL."""
    try:
        database_url = getenv("DATABASE_URL")
        if not database_url:
            raise RuntimeError("DATABASE_URL is not set in the environment")

        return await asyncpg.create_pool(
            dsn=database_url,
            min_size=2,
            max_size=10,
            ssl=True,
        )
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Failed to create database connection pool: {exc}") from exc


async def insert_compound(
    pool: asyncpg.Pool,
    name: str,
    formula: str,
    smiles: str,
    inchi: str,
) -> UUID:
    """Insert a compound row and return its generated UUID."""
    try:
        async with pool.acquire() as conn:
            compound_id = await conn.fetchval(
                """
                INSERT INTO compounds (name, formula, smiles, inchi)
                VALUES ($1, $2, $3, $4)
                RETURNING id
                """,
                name,
                formula,
                smiles,
                inchi,
            )
            return compound_id
    except Exception as exc:
        raise RuntimeError(f"Failed to insert compound '{name}': {exc}") from exc


async def get_or_create_compound(
    pool: asyncpg.Pool,
    name: str,
    formula: str,
    smiles: str,
    inchi: str,
) -> UUID:
    """Return an existing compound UUID by name, or create the compound."""
    try:
        async with pool.acquire() as conn:
            existing_id = await conn.fetchval(
                "SELECT id FROM compounds WHERE name = $1 LIMIT 1",
                name,
            )
            if existing_id:
                return existing_id

            compound_id = await conn.fetchval(
                """
                INSERT INTO compounds (name, formula, smiles, inchi)
                VALUES ($1, $2, $3, $4)
                RETURNING id
                """,
                name,
                formula,
                smiles,
                inchi,
            )
            return compound_id
    except Exception as exc:
        raise RuntimeError(f"Failed to get or create compound '{name}': {exc}") from exc


async def insert_document(
    pool: asyncpg.Pool,
    compound_id: UUID,
    filename: str,
    file_type: str,
) -> UUID:
    """Insert a document row for a compound and return its generated UUID."""
    try:
        async with pool.acquire() as conn:
            document_id = await conn.fetchval(
                """
                INSERT INTO documents (compound_id, filename, file_type)
                VALUES ($1, $2, $3)
                RETURNING id
                """,
                compound_id,
                filename,
                file_type,
            )
            return document_id
    except Exception as exc:
        raise RuntimeError(f"Failed to insert document '{filename}': {exc}") from exc


async def insert_chunk(
    pool: asyncpg.Pool,
    document_id: UUID,
    compound_id: UUID,
    content: str,
    embedding: list[float],
    cif_embedding: list[float] | None = None,
    file_type: str | None = None,
    chunk_type: str | None = None,
    parent_id: UUID | None = None,
    metadata: dict[str, Any] | None = None,
) -> UUID:
    """Insert a chunk with vector embeddings and JSONB metadata."""
    try:
        embedding_value = _vector_literal(embedding, expected_length=1024)
        cif_embedding_value = (
            _vector_literal(cif_embedding, expected_length=768)
            if cif_embedding is not None
            else None
        )

        async with pool.acquire() as conn:
            chunk_id = await conn.fetchval(
                """
                INSERT INTO chunks (
                    document_id,
                    compound_id,
                    content,
                    embedding,
                    cif_embedding,
                    file_type,
                    chunk_type,
                    parent_id,
                    metadata
                )
                VALUES (
                    $1,
                    $2,
                    $3,
                    $4::vector,
                    $5::vector,
                    $6,
                    $7,
                    $8,
                    $9::jsonb
                )
                RETURNING id
                """,
                document_id,
                compound_id,
                content,
                embedding_value,
                cif_embedding_value,
                file_type,
                chunk_type,
                parent_id,
                _metadata_json(metadata),
            )
            return chunk_id
    except Exception as exc:
        raise RuntimeError(f"Failed to insert chunk for document {document_id}: {exc}") from exc


async def semantic_search(
    pool: asyncpg.Pool,
    query_embedding: list[float],
    compound_id: UUID | None = None,
    file_type: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Search chunks by cosine similarity with optional compound and file filters."""
    try:
        query_vector = _vector_literal(query_embedding, expected_length=1024)
        conditions: list[str] = []
        params: list[Any] = [query_vector]
        next_param = 2

        if compound_id is not None:
            conditions.append(f"compound_id = ${next_param}")
            params.append(compound_id)
            next_param += 1

        if file_type is not None:
            conditions.append(f"file_type = ${next_param}")
            params.append(file_type)
            next_param += 1

        params.append(limit)
        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        query = f"""
            SELECT
                id,
                content,
                file_type,
                compound_id,
                document_id,
                metadata,
                1 - (embedding <=> $1::vector) AS similarity
            FROM chunks
            {where_clause}
            ORDER BY embedding <=> $1::vector
            LIMIT ${next_param}
        """

        async with pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
            return [
                {
                    "id": row["id"],
                    "content": row["content"],
                    "file_type": row["file_type"],
                    "compound_id": row["compound_id"],
                    "document_id": row["document_id"],
                    "metadata": _decode_metadata(row["metadata"]),
                    "similarity": row["similarity"],
                }
                for row in rows
            ]
    except Exception as exc:
        raise RuntimeError(f"Failed to run semantic search: {exc}") from exc


async def cross_file_lookup(
    pool: asyncpg.Pool,
    compound_id: UUID,
    target_file_type: str,
) -> list[dict[str, Any]]:
    """Return chunks for a compound from documents of the target file type."""
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT
                    c.content,
                    d.filename,
                    c.chunk_type,
                    c.metadata
                FROM chunks AS c
                JOIN documents AS d ON d.id = c.document_id
                WHERE c.compound_id = $1
                  AND d.file_type = $2
                ORDER BY d.filename, c.id
                """,
                compound_id,
                target_file_type,
            )
            return [
                {
                    "content": row["content"],
                    "filename": row["filename"],
                    "chunk_type": row["chunk_type"],
                    "metadata": _decode_metadata(row["metadata"]),
                }
                for row in rows
            ]
    except Exception as exc:
        raise RuntimeError(
            f"Failed cross-file lookup for compound {compound_id}: {exc}"
        ) from exc


async def get_parent_chunk(pool: asyncpg.Pool, parent_id: UUID) -> dict[str, Any]:
    """Fetch a single parent chunk by UUID."""
    try:
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, content, metadata
                FROM chunks
                WHERE id = $1
                """,
                parent_id,
            )
            if row is None:
                return {}

            return {
                "id": row["id"],
                "content": row["content"],
                "metadata": _decode_metadata(row["metadata"]),
            }
    except Exception as exc:
        raise RuntimeError(f"Failed to fetch parent chunk {parent_id}: {exc}") from exc


async def insert_molecular_fingerprint(
    pool: asyncpg.Pool,
    compound_id: UUID,
    fingerprint_bits: np.ndarray,
) -> None:
    """Insert a 2048-bit molecular fingerprint for a compound."""
    try:
        fingerprint = _fingerprint_literal(fingerprint_bits)

        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO molecular_fingerprints (compound_id, fingerprint)
                VALUES ($1, $2::bit(2048))
                """,
                compound_id,
                fingerprint,
            )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to insert molecular fingerprint for compound {compound_id}: {exc}"
        ) from exc


async def get_all_fingerprints(pool: asyncpg.Pool) -> list[dict[str, Any]]:
    """Return all molecular fingerprints as NumPy arrays keyed by compound UUID."""
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT compound_id, fingerprint::text AS fingerprint
                FROM molecular_fingerprints
                """
            )
            return [
                {
                    "compound_id": row["compound_id"],
                    "fingerprint": _fingerprint_array(row["fingerprint"]),
                }
                for row in rows
            ]
    except Exception as exc:
        raise RuntimeError(f"Failed to fetch molecular fingerprints: {exc}") from exc


async def insert_compound_similarity(
    pool: asyncpg.Pool,
    compound_a: UUID,
    compound_b: UUID,
    tanimoto: float,
) -> None:
    """Insert a compound similarity score, skipping an existing pair."""
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO compound_similarities (compound_a, compound_b, tanimoto)
                VALUES ($1, $2, $3)
                ON CONFLICT DO NOTHING
                """,
                compound_a,
                compound_b,
                tanimoto,
            )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to insert similarity for {compound_a} and {compound_b}: {exc}"
        ) from exc

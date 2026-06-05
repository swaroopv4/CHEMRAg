"""Main ingestion pipeline for chemistry RAG source documents."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any
from uuid import UUID

from dotenv import load_dotenv
from groq import Groq

from database.neon_client import (
    get_all_fingerprints,
    get_connection_pool,
    get_or_create_compound,
    insert_chunk,
    insert_compound_similarity,
    insert_document,
    insert_molecular_fingerprint,
)
from ingestion.chunker import chunk_parsed_output
from ingestion.contextual_enrichment import enrich_chunks_batch
from ingestion.embedder import ChemistryEmbedder, compute_tanimoto
from ingestion.parsers.cif_parser import parse_cif
from ingestion.parsers.mol2_parser import parse_mol2
from ingestion.parsers.pdf_parser import parse_pdf


load_dotenv()

logger = logging.getLogger(__name__)


def _create_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set in the environment")
    return Groq(api_key=api_key)


def _detect_file_type(file_path: str) -> str:
    suffix = Path(file_path).suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix == ".cif":
        return "cif"
    if suffix == ".mol2":
        return "mol2"
    raise ValueError(f"Unsupported file type for '{file_path}'")


async def _parse_file(file_path: str) -> dict[str, Any]:
    file_type = _detect_file_type(file_path)
    logger.info("Parsing %s file: %s", file_type, file_path)

    if file_type == "pdf":
        parsed_blocks = await parse_pdf(file_path)
    elif file_type == "cif":
        parsed_blocks = await asyncio.to_thread(parse_cif, file_path)
    elif file_type == "mol2":
        parsed_blocks = await asyncio.to_thread(parse_mol2, file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_type}")

    logger.info(
        "Parsed %s into %d blocks",
        Path(file_path).name,
        len(parsed_blocks),
    )
    return {
        "file_path": file_path,
        "file_type": file_type,
        "parsed_blocks": parsed_blocks,
    }


def _first_fingerprint(parsed_blocks: list[dict]) -> Any | None:
    for block in parsed_blocks:
        fingerprint = block.get("fingerprint")
        if fingerprint is not None:
            return fingerprint
    return None


def _assign_parent_indexes(chunks: list[dict]) -> list[dict]:
    indexed_chunks = []
    parent_index = -1

    for chunk in chunks:
        indexed_chunk = dict(chunk)
        if indexed_chunk.get("is_parent"):
            parent_index += 1
            indexed_chunk["_parent_index"] = parent_index
        else:
            indexed_chunk["_parent_index"] = parent_index
        indexed_chunks.append(indexed_chunk)

    return indexed_chunks


async def _insert_chunks_with_parent_links(
    pool: Any,
    document_id: UUID,
    compound_id: UUID,
    chunks: list[dict],
) -> int:
    parent_ids: dict[int, UUID] = {}
    chunks_created = 0

    for chunk in chunks:
        if not chunk.get("is_parent"):
            continue

        parent_index = int(chunk["_parent_index"])
        chunk_id = await insert_chunk(
            pool=pool,
            document_id=document_id,
            compound_id=compound_id,
            content=str(chunk.get("content") or ""),
            embedding=chunk["embedding"],
            cif_embedding=chunk.get("cif_embedding"),
            file_type=chunk.get("file_type"),
            chunk_type=chunk.get("chunk_type"),
            parent_id=None,
            metadata=chunk.get("metadata"),
        )
        parent_ids[parent_index] = chunk_id
        chunks_created += 1
        logger.debug("Inserted parent chunk %s for document %s", chunk_id, document_id)

    for chunk in chunks:
        if chunk.get("is_parent"):
            continue

        parent_index = int(chunk["_parent_index"])
        parent_id = parent_ids.get(parent_index)
        if parent_id is None:
            raise RuntimeError(
                f"Missing parent chunk UUID for child chunk index {parent_index}"
            )

        chunk_id = await insert_chunk(
            pool=pool,
            document_id=document_id,
            compound_id=compound_id,
            content=str(chunk.get("content") or ""),
            embedding=chunk["embedding"],
            cif_embedding=chunk.get("cif_embedding"),
            file_type=chunk.get("file_type"),
            chunk_type=chunk.get("chunk_type"),
            parent_id=parent_id,
            metadata=chunk.get("metadata"),
        )
        chunks_created += 1
        logger.debug(
            "Inserted child chunk %s for parent chunk %s",
            chunk_id,
            parent_id,
        )

    return chunks_created


async def _insert_similarity_rows(
    pool: Any,
    compound_id: UUID,
    fingerprints: list[Any],
) -> None:
    if not fingerprints:
        logger.info("No molecular fingerprints found; skipping similarity computation")
        return

    logger.info("Fetching existing molecular fingerprints for Tanimoto comparison")
    existing_fingerprints = await get_all_fingerprints(pool)
    for fingerprint in fingerprints:
        for row in existing_fingerprints:
            other_compound_id = row["compound_id"]
            if other_compound_id == compound_id:
                continue

            tanimoto = compute_tanimoto(fingerprint, row["fingerprint"])
            await insert_compound_similarity(
                pool=pool,
                compound_a=compound_id,
                compound_b=other_compound_id,
                tanimoto=tanimoto,
            )
            logger.debug(
                "Inserted Tanimoto similarity %.4f for %s and %s",
                tanimoto,
                compound_id,
                other_compound_id,
            )


async def ingest_documents(file_paths: list[str], compound_name: str) -> dict:
    """Ingest source documents for a compound into Neon with enriched embeddings."""
    pool = None
    try:
        logger.info("Starting ingestion for compound '%s'", compound_name)
        logger.info("Initializing database pool, Groq client, and embedder")
        pool = await get_connection_pool()
        groq_client = _create_groq_client()
        embedder = ChemistryEmbedder()

        logger.info("Creating or finding compound record for '%s'", compound_name)
        compound_id = await get_or_create_compound(
            pool=pool,
            name=compound_name,
            formula="",
            smiles="",
            inchi="",
        )

        logger.info("Parsing %d files concurrently", len(file_paths))
        parsed_files = await asyncio.gather(
            *[_parse_file(file_path) for file_path in file_paths]
        )

        documents_processed = 0
        chunks_created = 0
        processed_files: list[str] = []
        new_fingerprints: list[Any] = []

        for parsed_file in parsed_files:
            file_path = parsed_file["file_path"]
            file_type = parsed_file["file_type"]
            parsed_blocks = parsed_file["parsed_blocks"]
            filename = Path(file_path).name

            logger.info("Inserting document record for %s", filename)
            document_id = await insert_document(
                pool=pool,
                compound_id=compound_id,
                filename=filename,
                file_type=file_type,
            )

            logger.info("Chunking parsed output for %s", filename)
            chunks = chunk_parsed_output(parsed_blocks)
            chunks = _assign_parent_indexes(chunks)

            logger.info("Contextually enriching %d chunks for %s", len(chunks), filename)
            enriched_chunks = await enrich_chunks_batch(
                chunks=chunks,
                document_name=filename,
                compound_name=compound_name,
                file_type=file_type,
                client=groq_client,
            )

            logger.info("Embedding %d enriched chunks for %s", len(chunks), filename)
            embedded_chunks = embedder.embed_chunks(enriched_chunks)

            if file_type == "mol2":
                fingerprint = _first_fingerprint(parsed_blocks)
                if fingerprint is not None:
                    logger.info("Inserting molecular fingerprint for %s", compound_name)
                    await insert_molecular_fingerprint(pool, compound_id, fingerprint)
                    new_fingerprints.append(fingerprint)

            logger.info("Inserting parent and child chunks for %s", filename)
            chunks_created += await _insert_chunks_with_parent_links(
                pool=pool,
                document_id=document_id,
                compound_id=compound_id,
                chunks=embedded_chunks,
            )

            documents_processed += 1
            processed_files.append(file_path)
            logger.info("Finished processing %s", filename)

        logger.info("Computing compound similarities after document ingestion")
        await _insert_similarity_rows(pool, compound_id, new_fingerprints)

        summary = {
            "compound_id": str(compound_id),
            "compound_name": compound_name,
            "documents_processed": documents_processed,
            "chunks_created": chunks_created,
            "files": processed_files,
        }
        logger.info("Ingestion complete: %s", summary)
        return summary
    except Exception as exc:
        logger.exception("Ingestion failed for compound '%s': %s", compound_name, exc)
        raise RuntimeError(f"Failed to ingest documents for '{compound_name}': {exc}") from exc
    finally:
        if pool is not None:
            logger.info("Closing database connection pool")
            await pool.close()

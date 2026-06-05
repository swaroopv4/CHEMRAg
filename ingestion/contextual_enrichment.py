"""Contextual chunk enrichment using Groq-hosted Llama models."""

from __future__ import annotations

import asyncio
import os
from typing import Any

from dotenv import load_dotenv
from groq import Groq


load_dotenv()


MODEL_NAME = "llama-3.1-8b-instant"
SYSTEM_PROMPT = (
    "You are a chemistry document assistant. Given a chunk of text from a\n"
    "   chemistry document, write 1-2 sentences of context explaining what\n"
    "   this chunk discusses in relation to the full document. Be specific\n"
    "   about chemistry concepts. Output only the context sentences, nothing else."
)


def _get_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set in the environment")
    return Groq(api_key=api_key)


def _extract_context(response: Any) -> str:
    content = response.choices[0].message.content
    return str(content or "").strip()


async def enrich_chunk(
    client: Groq,
    chunk_content: str,
    document_name: str,
    compound_name: str,
    file_type: str,
) -> str:
    """Generate a chemistry-specific context prefix and prepend it to a chunk."""
    user_message = (
        f"Document: {document_name}\n"
        f"Compound: {compound_name}\n"
        f"File type: {file_type}\n"
        f"Chunk:\n{chunk_content}"
    )

    response = await asyncio.to_thread(
        client.chat.completions.create,
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        max_tokens=150,
        temperature=0,
    )
    context_sentences = _extract_context(response)
    return f"{context_sentences}\n\n{chunk_content}"


async def enrich_chunks_batch(
    chunks: list[dict],
    document_name: str,
    compound_name: str,
    file_type: str,
    client: Groq | None = None,
) -> list[dict]:
    """Enrich chunks sequentially with rate limit protection."""
    client = client or _get_client()
    updated_chunks = []

    for i, chunk in enumerate(chunks):
        try:
            enriched_content = await enrich_chunk(
                client=client,
                chunk_content=str(chunk.get("content") or ""),
                document_name=document_name,
                compound_name=compound_name,
                file_type=file_type,
            )
            updated = dict(chunk)
            updated["content"] = enriched_content
            updated_chunks.append(updated)
            print(f"  Enriched chunk {i+1}/{len(chunks)}")

            # Pause every 5 chunks to stay under 6000 TPM limit
            if (i + 1) % 5 == 0:
                print("  Rate limit pause (2s)...")
                await asyncio.sleep(2)

        except Exception as e:
            print(f"  Skipping enrichment for chunk {i+1}: {e}")
            updated_chunks.append(dict(chunk))
            await asyncio.sleep(3)

    return updated_chunks
"""Token-aware semantic chunking for parsed chemistry documents."""

from __future__ import annotations

from typing import Any

import tiktoken


ENCODING_NAME = "cl100k_base"


def _block_text(parsed_block: dict[str, Any]) -> str:
    return str(parsed_block.get("text") or "")


def _block_metadata(
    parsed_block: dict[str, Any],
    token_count: int,
    start_token: int,
    end_token: int,
    chunk_index: int | None = None,
) -> dict[str, Any]:
    metadata = dict(parsed_block.get("metadata") or {})
    metadata.update(
        {
            "token_count": token_count,
            "start_token": start_token,
            "end_token": end_token,
        }
    )
    if chunk_index is not None:
        metadata["chunk_index"] = chunk_index
    return metadata


def _token_windows(
    tokens: list[int],
    max_tokens: int,
    overlap_tokens: int,
) -> list[tuple[int, int]]:
    if not tokens:
        return [(0, 0)]
    if len(tokens) <= max_tokens:
        return [(0, len(tokens))]

    step = max_tokens - overlap_tokens
    windows = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        windows.append((start, end))
        if end == len(tokens):
            break
        start += step
    return windows


def chunk_parsed_output(
    parsed_blocks: list[dict],
    max_tokens: int = 512,
    overlap_tokens: int = 50,
) -> list[dict]:
    """Create parent and child chunks from parser output using token windows."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than 0")
    if overlap_tokens < 0:
        raise ValueError("overlap_tokens cannot be negative")
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens")

    encoding = tiktoken.get_encoding(ENCODING_NAME)
    chunks: list[dict] = []

    for parsed_block in parsed_blocks:
        text = _block_text(parsed_block)
        file_type = str(parsed_block.get("file_type") or "")
        section = str(parsed_block.get("section") or "")
        tokens = encoding.encode(text)
        total_tokens = len(tokens)

        chunks.append(
            {
                "content": text,
                "file_type": file_type,
                "section": section,
                "chunk_type": "parent",
                "metadata": _block_metadata(
                    parsed_block,
                    token_count=total_tokens,
                    start_token=0,
                    end_token=total_tokens,
                ),
                "is_parent": True,
            }
        )

        for chunk_index, (start_token, end_token) in enumerate(
            _token_windows(tokens, max_tokens, overlap_tokens)
        ):
            chunk_tokens = tokens[start_token:end_token]
            chunk_text = encoding.decode(chunk_tokens) if chunk_tokens else ""
            chunks.append(
                {
                    "content": chunk_text,
                    "file_type": file_type,
                    "section": section,
                    "chunk_type": "child",
                    "metadata": _block_metadata(
                        parsed_block,
                        token_count=len(chunk_tokens),
                        start_token=start_token,
                        end_token=end_token,
                        chunk_index=chunk_index,
                    ),
                    "is_parent": False,
                }
            )

    return chunks

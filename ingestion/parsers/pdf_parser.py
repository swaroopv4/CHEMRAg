"""PDF parsing helpers backed by LlamaParse."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from llama_parse import LlamaParse


load_dotenv()


def _section_from_metadata(metadata: dict[str, Any]) -> str:
    for key in ("section", "section_title", "heading", "title"):
        value = metadata.get(key)
        if value:
            return str(value)
    return ""


def _page_from_metadata(metadata: dict[str, Any], fallback: int) -> int:
    for key in ("page", "page_number", "page_label"):
        value = metadata.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return fallback


def _document_text(document: Any) -> str:
    if hasattr(document, "text"):
        return str(document.text)
    if hasattr(document, "get_content"):
        return str(document.get_content())
    return str(document)


async def parse_pdf(file_path: str) -> list[dict]:
    """Parse a PDF file into page-like markdown text blocks with metadata."""
    try:
        path = Path(file_path)
        if not path.is_file():
            raise ValueError(f"PDF file does not exist: {file_path}")

        api_key = os.getenv("LLAMA_CLOUD_API_KEY")
        if not api_key:
            raise ValueError("LLAMA_CLOUD_API_KEY is not set in the environment")

        parser = LlamaParse(api_key=api_key, result_type="markdown")
        if hasattr(parser, "aload_data"):
            documents = await parser.aload_data(str(path))
        else:
            documents = parser.load_data(str(path))

        parsed_pages: list[dict] = []
        for index, document in enumerate(documents, start=1):
            metadata = getattr(document, "metadata", {}) or {}
            parsed_pages.append(
                {
                    "text": _document_text(document),
                    "page": _page_from_metadata(metadata, index),
                    "section": _section_from_metadata(metadata),
                    "file_type": "pdf",
                }
            )

        return parsed_pages
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to parse PDF file '{file_path}': {exc}") from exc

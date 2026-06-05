"""CLI entry point for the chemistry RAG project."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from dotenv import load_dotenv

from agent.rag_agent import run_query
from ingestion.ingest import ingest_documents


load_dotenv()


def _json_default(value: Any) -> str:
    return str(value)


def _print_source_chunks(result: dict) -> None:
    chunks = result.get("reranked_chunks") or result.get("retrieved_chunks") or []
    if not chunks:
        print("\nNo source chunks returned.")
        return

    print("\nTop source chunks:")
    for index, chunk in enumerate(chunks[:3], start=1):
        filename = chunk.get("filename") or chunk.get("document_id") or "unknown"
        score = (
            chunk.get("rerank_score")
            or chunk.get("similarity")
            or chunk.get("tanimoto")
            or ""
        )
        content = chunk.get("content") or chunk.get("child_content") or str(chunk)
        snippet = content.replace("\n", " ")[:500]
        print(f"\n[{index}] Source: {filename}")
        if score != "":
            print(f"Score: {score}")
        print(snippet)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chemistry RAG ingestion and query CLI."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Ingest PDF, CIF, and MOL2 documents for a compound.",
    )
    ingest_parser.add_argument(
        "--files",
        nargs="+",
        required=True,
        help="One or more file paths to ingest.",
    )
    ingest_parser.add_argument(
        "--compound",
        required=True,
        help="Compound name.",
    )

    query_parser = subparsers.add_parser(
        "query",
        help="Query the chemistry RAG agent.",
    )
    query_parser.add_argument(
        "--query",
        required=True,
        help="Question or retrieval query.",
    )
    query_parser.add_argument(
        "--compound-id",
        default=None,
        help="Optional compound UUID filter.",
    )
    query_parser.add_argument(
        "--file-type",
        default=None,
        help="Optional target file type for cross-file lookup.",
    )
    query_parser.add_argument(
        "--smiles",
        default=None,
        help="Optional SMILES string for structural similarity search.",
    )

    return parser


def main() -> int:
    """Parse CLI arguments and run the selected chemistry RAG command."""
    parser = _build_parser()
    args = parser.parse_args()

    try:
        if args.command == "ingest":
            summary = asyncio.run(
                ingest_documents(
                    file_paths=args.files,
                    compound_name=args.compound,
                )
            )
            print(json.dumps(summary, indent=2, default=_json_default))
            return 0

        if args.command == "query":
            result = asyncio.run(
                run_query(
                    query=args.query,
                    compound_id=args.compound_id,
                    target_file_type=args.file_type,
                    input_smiles=args.smiles,
                )
            )
            print("\nAnswer:")
            print(result.get("answer") or "No answer returned.")
            _print_source_chunks(result)
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

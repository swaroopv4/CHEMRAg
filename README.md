# CHEMRAg - Chemistry Document RAG System

CHEMRAg is a Retrieval-Augmented Generation system for chemistry documents. It
supports ingestion, chunking, embedding, retrieval, answer generation, and
evaluation workflows for chemistry-focused source material such as PDFs, CIF
crystallography files, and MOL2 molecular structure files.

The repository is currently a CLI/library project. It does not include a
Streamlit UI or FastAPI server, so deployment support is intentionally focused
on local execution and Docker rather than a fake web deployment.

## Project Overview

CHEMRAg turns chemistry documents into searchable, grounded context for a RAG
agent. The ingestion pipeline parses source files, creates parent and child
chunks, enriches chunks with short chemistry-specific context, embeds the
chunks, and stores them in Neon/Postgres with pgvector. The agent then routes
queries through semantic search, structural similarity search, or cross-file
lookup before generating an answer.

## Problem Statement

Chemistry projects often involve mixed technical artifacts: papers, crystal
structures, molecular files, and experimental notes. Finding evidence across
those formats is slow and error-prone. CHEMRAg provides a structured pipeline
for indexing chemistry documents and retrieving relevant context for grounded
question answering.

## Key Features

- PDF parsing with LlamaParse into markdown-like text blocks.
- CIF parsing with pymatgen for formula, lattice parameters, space group,
  density, volume, and atomic sites.
- MOL2 parsing with RDKit for SMILES, InChI, formula, molecular properties,
  atom/bond tables, and Morgan fingerprints.
- Token-aware parent/child chunking with overlap for search chunks.
- Contextual chunk enrichment with Groq-hosted Llama models.
- BGE-M3 embeddings for semantic search and MatSciBERT embeddings for CIF
  chunks.
- Neon/Postgres storage with pgvector, JSONB metadata, and molecular
  fingerprints.
- LangGraph RAG agent with query classification, query expansion, retrieval,
  reranking, context expansion, generation, and self-reflection.
- LangSmith evaluation scaffold for natural language QA, structural similarity,
  and cross-file lookup datasets.

## Architecture

```text
Source files
  |-- PDF -> LlamaParse
  |-- CIF -> pymatgen
  |-- MOL2 -> RDKit
        |
        v
Parsed blocks -> token chunker -> contextual enrichment
        |
        v
BGE-M3 embeddings (+ MatSciBERT for CIF) -> Neon/Postgres + pgvector
        |
        v
LangGraph agent
  query classifier -> query expander -> retriever -> reranker
  -> parent context expansion -> generator -> relevance grader
```

## Tech Stack

- Python 3.11
- LangGraph and LangChain Core
- LangSmith for tracing and evaluation
- Groq API for generation and contextual enrichment
- LlamaParse for PDF parsing
- pymatgen for CIF parsing
- RDKit for MOL2 parsing and fingerprints
- FlagEmbedding BGE-M3 for semantic embeddings
- Transformers / MatSciBERT for CIF-specific embeddings
- Neon/Postgres, asyncpg, pgvector
- Docker for reproducible local execution

## Repository Structure

```text
.
|-- agent/                  # LangGraph agent, prompts, and retrieval tools
|-- database/               # asyncpg Neon/Postgres client
|-- ingestion/              # parsers, chunker, enrichment, embedder, pipeline
|-- evaluation/             # LangSmith evaluation setup
|-- data/sample/            # tiny safe demo files only
|-- examples/               # example queries and workflows
|-- scripts/                # smoke checks and local utilities
|-- tests/                  # static smoke tests
|-- schema.sql              # Postgres/pgvector schema
|-- main.py                 # CLI entrypoint
|-- requirements.txt        # pinned runtime dependencies
|-- Dockerfile              # CLI/library container
|-- .env.example            # placeholder environment variables
`-- .github/workflows/ci.yml
```

## Setup Instructions

Use Python 3.11. A fresh local setup looks like this:

```bash
git clone https://github.com/swaroopv4/CHEMRAg.git
cd CHEMRAg
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

## Environment Variables

Create `.env` from `.env.example` and fill in real values locally. Never commit
`.env`.

| Variable | Purpose |
| --- | --- |
| `GROQ_API_KEY` | Groq API key for contextual enrichment and answer generation |
| `LLAMA_CLOUD_API_KEY` | LlamaParse API key for PDF parsing |
| `DATABASE_URL` | Neon/Postgres connection string with SSL enabled |
| `LANGCHAIN_API_KEY` | LangSmith API key |
| `LANGCHAIN_TRACING_V2` | Enable LangSmith tracing, usually `true` |
| `LANGCHAIN_ENDPOINT` | LangSmith endpoint |
| `LANGCHAIN_PROJECT` | LangSmith project name |
| `HF_TOKEN` | Hugging Face token for model downloads if needed |
| `BGE_MODEL_NAME` | BGE embedding model name, default `BAAI/bge-m3` |
| `MATSCIBERT_MODEL_NAME` | MatSciBERT model name |

## Database Setup

Create a Neon/Postgres database with pgvector enabled, then apply the schema:

```bash
psql "$DATABASE_URL" -f schema.sql
```

The schema creates compounds, documents, chunks, molecular fingerprints, and
compound similarity tables.

## How To Run Locally

Show CLI help:

```bash
python main.py --help
```

Run the smoke check:

```bash
python scripts/smoke_test.py
python -m unittest discover -s tests
```

## How To Ingest Chemistry Documents

Place private documents in an ignored local directory such as `data/raw/` or
outside the repository. Then run:

```bash
python main.py ingest --files data/raw/aspirin.pdf data/raw/aspirin.cif data/raw/aspirin.mol2 --compound "Aspirin"
```

For a tiny demo file:

```bash
python main.py ingest --files data/sample/example_water.mol2 --compound "Water"
```

Ingestion requires valid API keys, a reachable Neon database, and model
dependencies installed.

## How To Ask Questions

Natural language query:

```bash
python main.py query --query "What is the lattice parameter of aspirin?"
```

Compound-filtered query:

```bash
python main.py query --query "List relevant chemical properties." --compound-id "<compound-uuid>"
```

Cross-file lookup:

```bash
python main.py query --query "Find related CIF crystallography context." --compound-id "<compound-uuid>" --file-type cif
```

Structural similarity:

```bash
python main.py query --query "Find compounds structurally similar to aspirin." --smiles "CC(=O)Oc1ccccc1C(=O)O"
```

## Example Queries

- What is the compound discussed in this paper?
- Summarize the key experimental method.
- What evidence supports the answer?
- List relevant chemical properties mentioned in the document.
- What lattice parameters are reported?
- Which compounds are structurally similar to this SMILES string?

## Evaluation Approach

`evaluation/evaluate.py` defines LangSmith datasets for:

- Natural language chemistry QA.
- Structural similarity examples using SMILES.
- Cross-file lookup examples.

It uses LangSmith `evaluate()` with `LangChainStringEvaluator` criteria for
correctness, relevance, and faithfulness. Evaluation requires LangSmith
credentials and a live configured RAG stack.

## Deployment Instructions

This project is CLI/library-only. It does not expose a web server, so the
supported deployment target is Docker for reproducible execution.

Build:

```bash
docker build -t chemrag .
```

Run help:

```bash
docker run --rm --env-file .env chemrag python main.py --help
```

Run ingestion:

```bash
docker run --rm --env-file .env -v "$PWD/data:/app/data" chemrag \
  python main.py ingest --files data/raw/aspirin.mol2 --compound "Aspirin"
```

Run query:

```bash
docker run --rm --env-file .env chemrag \
  python main.py query --query "What chemical properties are mentioned?"
```

## Limitations

- Full ingestion requires external services: Groq, LlamaParse, Hugging Face
  model downloads, and Neon/Postgres with pgvector.
- The repository currently provides a CLI, not a hosted web UI or API server.
- Parser quality depends on source document quality and upstream parser support.
- Answers are only as grounded as the retrieved context available in the
  database.
- CI uses smoke/static tests and does not run live API or database calls.

## Future Improvements

- Add a lightweight FastAPI or Streamlit interface.
- Add fixtures and mocked integration tests for ingestion and retrieval.
- Improve schema migrations with Alembic or a migration runner.
- Add richer citation formatting with filenames and page numbers.
- Add batch ingestion manifests and resumable ingestion jobs.
- Add local embedding/model cache configuration for production deployments.

## License

This project is released under the MIT License. See `LICENSE`.

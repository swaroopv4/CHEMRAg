CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS compounds (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT UNIQUE NOT NULL,
    formula TEXT,
    smiles TEXT,
    inchi TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    compound_id UUID NOT NULL REFERENCES compounds(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    compound_id UUID NOT NULL REFERENCES compounds(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    embedding VECTOR(1024) NOT NULL,
    cif_embedding VECTOR(768),
    file_type TEXT,
    chunk_type TEXT,
    parent_id UUID REFERENCES chunks(id) ON DELETE SET NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS molecular_fingerprints (
    compound_id UUID PRIMARY KEY REFERENCES compounds(id) ON DELETE CASCADE,
    fingerprint BIT(2048) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS compound_similarities (
    compound_a UUID NOT NULL REFERENCES compounds(id) ON DELETE CASCADE,
    compound_b UUID NOT NULL REFERENCES compounds(id) ON DELETE CASCADE,
    tanimoto DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (compound_a, compound_b)
);

CREATE INDEX IF NOT EXISTS idx_documents_compound_id
    ON documents(compound_id);

CREATE INDEX IF NOT EXISTS idx_chunks_compound_id
    ON chunks(compound_id);

CREATE INDEX IF NOT EXISTS idx_chunks_document_id
    ON chunks(document_id);

CREATE INDEX IF NOT EXISTS idx_chunks_parent_id
    ON chunks(parent_id);

CREATE INDEX IF NOT EXISTS idx_chunks_file_type
    ON chunks(file_type);

CREATE INDEX IF NOT EXISTS idx_chunks_metadata
    ON chunks USING gin(metadata);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

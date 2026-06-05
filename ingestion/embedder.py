"""Embedding utilities for chemistry RAG chunks and molecular fingerprints."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
from dotenv import load_dotenv
from FlagEmbedding import BGEM3FlagModel
from transformers import AutoModel, AutoTokenizer


load_dotenv()


class ChemistryEmbedder:
    """Generate text embeddings with BGE-M3 and MatSciBERT."""

    def __init__(self):
        """Load BGE-M3 and MatSciBERT models from environment configuration."""
        self.hf_token = os.getenv("HF_TOKEN")
        self.bge_model_name = os.getenv("BGE_MODEL_NAME")
        self.matscibert_model_name = os.getenv("MATSCIBERT_MODEL_NAME")

        if not self.bge_model_name:
            raise ValueError("BGE_MODEL_NAME is not set in the environment")
        if not self.matscibert_model_name:
            raise ValueError("MATSCIBERT_MODEL_NAME is not set in the environment")

        self.bge_model = BGEM3FlagModel(self.bge_model_name, use_fp16=True)
        self.matscibert_tokenizer = AutoTokenizer.from_pretrained(
            self.matscibert_model_name,
            token=self.hf_token,
        )
        self.matscibert_model = AutoModel.from_pretrained(
            self.matscibert_model_name,
            token=self.hf_token,
        )

        if hasattr(self.bge_model, "eval"):
            self.bge_model.eval()
        elif hasattr(self.bge_model, "model") and hasattr(self.bge_model.model, "eval"):
            self.bge_model.model.eval()
        self.matscibert_model.eval()

    def embed_text_bge(self, texts: list[str]) -> list[list[float]]:
        """Embed text with BGE-M3 and return 1024-dimensional dense vectors."""
        if not texts:
            return []

        output = self.bge_model.encode(
            texts,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        dense_vectors = output["dense_vecs"] if isinstance(output, dict) else output
        dense_array = np.asarray(dense_vectors, dtype=np.float32)
        return dense_array.tolist()

    def embed_text_matscibert(self, texts: list[str]) -> list[list[float]]:
        """Embed text with MatSciBERT CLS vectors and return 768-dimensional vectors."""
        if not texts:
            return []

        inputs = self.matscibert_tokenizer(
            texts,
            max_length=512,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )

        with torch.no_grad():
            outputs = self.matscibert_model(**inputs)
            cls_vectors = outputs.last_hidden_state[:, 0, :]

        return cls_vectors.detach().cpu().numpy().astype(np.float32).tolist()

    def embed_chunks(self, chunks: list[dict]) -> list[dict]:
        """Add BGE-M3 embeddings to all chunks and MatSciBERT embeddings to CIF chunks."""
        if not chunks:
            return []

        updated_chunks = [dict(chunk) for chunk in chunks]
        texts = [str(chunk.get("content") or "") for chunk in updated_chunks]
        bge_embeddings = self.embed_text_bge(texts)

        for chunk, embedding in zip(updated_chunks, bge_embeddings):
            chunk["embedding"] = embedding

        cif_indexes = [
            index
            for index, chunk in enumerate(updated_chunks)
            if chunk.get("file_type") == "cif"
        ]
        if cif_indexes:
            cif_texts = [texts[index] for index in cif_indexes]
            cif_embeddings = self.embed_text_matscibert(cif_texts)
            for index, cif_embedding in zip(cif_indexes, cif_embeddings):
                updated_chunks[index]["cif_embedding"] = cif_embedding

        return updated_chunks


def compute_tanimoto(fp1: np.ndarray, fp2: np.ndarray) -> float:
    """Compute Tanimoto similarity between two binary Morgan fingerprints."""
    bits1 = np.asarray(fp1).astype(bool)
    bits2 = np.asarray(fp2).astype(bool)

    intersection = float(np.logical_and(bits1, bits2).sum())
    len1 = float(bits1.sum())
    len2 = float(bits2.sum())
    denominator = len1 + len2 - intersection

    if denominator == 0:
        return 0.0

    similarity = intersection / denominator
    return float(max(0.0, min(1.0, similarity)))

"""LangSmith evaluation utilities for the chemistry RAG agent."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from dotenv import load_dotenv
from langsmith import Client
from langsmith.evaluation import LangChainStringEvaluator, evaluate

from agent.rag_agent import run_query


load_dotenv()


DATASETS = {
    "chem-nl-qa": {
        "description": "Natural language chemistry QA pairs.",
        "examples": [
            {
                "inputs": {
                    "query": "What are the key physical properties of aspirin?"
                },
                "outputs": {
                    "answer": "Aspirin properties should include molecular formula, molecular weight, and relevant physical or chemical characteristics."
                },
            },
            {
                "inputs": {
                    "query": "Describe the molecular structure of caffeine."
                },
                "outputs": {
                    "answer": "Caffeine should be described in terms of its heterocyclic structure, nitrogen atoms, formula, and molecular properties."
                },
            },
            {
                "inputs": {
                    "query": "What synthesis information is available for acetaminophen?"
                },
                "outputs": {
                    "answer": "The answer should cite available synthesis or preparation context for acetaminophen and state when context is insufficient."
                },
            },
        ],
    },
    "chem-struct-sim": {
        "description": "Structural similarity queries using SMILES inputs.",
        "examples": [
            {
                "inputs": {
                    "query": "Find compounds structurally similar to aspirin.",
                    "input_smiles": "CC(=O)Oc1ccccc1C(=O)O",
                },
                "outputs": {
                    "answer": "The answer should rank compounds by Tanimoto similarity to aspirin-like structures."
                },
            },
            {
                "inputs": {
                    "query": "Which compounds are structurally similar to benzene?",
                    "input_smiles": "c1ccccc1",
                },
                "outputs": {
                    "answer": "The answer should identify aromatic compounds with high fingerprint similarity."
                },
            },
        ],
    },
    "chem-crossfile": {
        "description": "Cross-file lookup examples across chemistry document types.",
        "examples": [
            {
                "inputs": {
                    "query": "Find CIF crystallography context related to this compound.",
                    "compound_id": "00000000-0000-0000-0000-000000000001",
                    "target_file_type": "cif",
                },
                "outputs": {
                    "answer": "The answer should cite related CIF chunks such as lattice parameters or atomic sites."
                },
            },
            {
                "inputs": {
                    "query": "Find MOL2 molecular structure context for this compound.",
                    "compound_id": "00000000-0000-0000-0000-000000000002",
                    "target_file_type": "mol2",
                },
                "outputs": {
                    "answer": "The answer should cite related MOL2 chunks such as molecular properties, atoms, or bonds."
                },
            },
        ],
    },
}


def _get_or_create_dataset(client: Client, name: str, description: str) -> Any:
    try:
        if client.has_dataset(dataset_name=name):
            return client.read_dataset(dataset_name=name)
    except Exception:
        pass

    return client.create_dataset(dataset_name=name, description=description)


def _existing_example_keys(client: Client, dataset_id: Any) -> set[str]:
    try:
        examples = client.list_examples(dataset_id=dataset_id)
        return {json.dumps(example.inputs, sort_keys=True) for example in examples}
    except Exception:
        return set()


def create_evaluation_datasets(client: Client) -> None:
    """Create LangSmith chemistry evaluation datasets and seed examples."""
    for dataset_name, spec in DATASETS.items():
        dataset = _get_or_create_dataset(
            client=client,
            name=dataset_name,
            description=spec["description"],
        )
        existing_keys = _existing_example_keys(client, dataset.id)

        for example in spec["examples"]:
            example_key = json.dumps(example["inputs"], sort_keys=True)
            if example_key in existing_keys:
                continue

            client.create_example(
                inputs=example["inputs"],
                outputs=example["outputs"],
                dataset_id=dataset.id,
            )


def _predict(inputs: dict) -> dict:
    result = asyncio.run(
        run_query(
            query=inputs["query"],
            compound_id=inputs.get("compound_id"),
            target_file_type=inputs.get("target_file_type"),
            input_smiles=inputs.get("input_smiles"),
        )
    )
    return {
        "answer": result.get("answer", ""),
        "retrieved_chunks": result.get("retrieved_chunks", []),
        "context": result.get("context_with_parents", []),
    }


def _evaluation_results_url(results: Any) -> str:
    for attr in ("url", "experiment_url"):
        value = getattr(results, attr, None)
        if value:
            return str(value)
    return ""


def _prepare_answer_data(run: Any, example: Any) -> dict:
    return {
        "prediction": run.outputs.get("answer", ""),
        "reference": example.outputs.get("answer", ""),
        "input": example.inputs.get("query", ""),
    }


def _prepare_faithfulness_data(run: Any, example: Any) -> dict:
    return {
        "prediction": run.outputs.get("answer", ""),
        "reference": str(run.outputs.get("context", "")),
        "input": example.inputs.get("query", ""),
    }


def run_evaluation(dataset_name: str) -> Any:
    """Run LangSmith evaluation for the chemistry RAG agent."""
    evaluators = [
        LangChainStringEvaluator(
            "labeled_criteria",
            config={
                "criteria": {
                    "correctness": "Is the prediction correct compared with the reference answer?"
                },
            },
            prepare_data=_prepare_answer_data,
        ),
        LangChainStringEvaluator(
            "labeled_criteria",
            config={
                "criteria": {
                    "relevance": "Does the prediction directly address the user's chemistry query?"
                },
            },
            prepare_data=_prepare_answer_data,
        ),
        LangChainStringEvaluator(
            "labeled_criteria",
            config={
                "criteria": {
                    "faithfulness": "Is the answer supported by the retrieved context and citations?"
                },
            },
            prepare_data=_prepare_faithfulness_data,
        ),
    ]

    results = evaluate(
        _predict,
        data=dataset_name,
        evaluators=evaluators,
        experiment_prefix="chemrag-v1",
    )

    print(f"Evaluation complete for dataset: {dataset_name}")
    results_url = _evaluation_results_url(results)
    if results_url:
        print(f"Results: {results_url}")
    else:
        print(results)

    return results

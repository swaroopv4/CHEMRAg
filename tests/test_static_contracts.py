"""Static smoke tests that avoid network and model downloads."""

from __future__ import annotations

import ast
import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


def function_names(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


class StaticContractTests(unittest.TestCase):
    def test_ingestion_entrypoint_exists(self) -> None:
        names = function_names(ROOT / "ingestion" / "ingest.py")
        self.assertIn("ingest_documents", names)

    def test_rag_query_entrypoint_exists(self) -> None:
        names = function_names(ROOT / "agent" / "rag_agent.py")
        self.assertIn("run_query", names)

    def test_prompt_constants_exist(self) -> None:
        prompts = (ROOT / "agent" / "prompts.py").read_text(encoding="utf-8")
        self.assertIn("QUERY_CLASSIFIER_PROMPT", prompts)
        self.assertIn("GENERATOR_PROMPT", prompts)

    def test_sample_document_exists(self) -> None:
        self.assertTrue((ROOT / "data" / "sample" / "example_water.mol2").exists())


if __name__ == "__main__":
    unittest.main()

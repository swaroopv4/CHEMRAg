"""Local smoke checks for the CHEMRAg repository."""

from __future__ import annotations

import importlib
import pathlib
import py_compile
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def compile_project() -> None:
    for path in ROOT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        py_compile.compile(str(path), doraise=True)


def import_optional(module_name: str) -> None:
    try:
        importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        print(f"SKIP optional import {module_name}: {exc}")
    else:
        print(f"OK import {module_name}")


def main() -> int:
    compile_project()
    print("OK compile all Python files")

    import_optional("agent.prompts")
    import_optional("ingestion.ingest")
    import_optional("agent.rag_agent")

    sample_file = ROOT / "data" / "sample" / "example_water.mol2"
    if not sample_file.exists():
        raise FileNotFoundError(sample_file)
    print(f"OK sample file exists: {sample_file.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

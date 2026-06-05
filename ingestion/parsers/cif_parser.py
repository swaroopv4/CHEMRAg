"""CIF parsing helpers for crystallographic structure files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pymatgen.io.cif import CifParser


def _as_float(value: Any) -> float:
    return float(value)


def _format_metadata_block(title: str, metadata: dict[str, Any]) -> str:
    lines = [title]
    for key, value in metadata.items():
        lines.append(f"{key}: {value}")
    return "\n".join(lines)


def parse_cif(file_path: str) -> list[dict]:
    """Parse a CIF file into structured crystallographic text blocks."""
    try:
        path = Path(file_path)
        if not path.is_file():
            raise ValueError(f"CIF file does not exist: {file_path}")

        parser = CifParser(str(path))
        structures = parser.get_structures(primitive=False)
        if not structures:
            raise ValueError(f"No structures found in CIF file: {file_path}")

        structure = structures[0]
        lattice = structure.lattice
        composition = structure.composition
        formula = composition.reduced_formula

        space_group = ""
        try:
            space_group = str(structure.get_space_group_info()[0])
        except Exception:
            space_group = ""

        overview_metadata = {
            "chemical_formula": formula,
            "space_group": space_group,
            "density": _as_float(structure.density),
            "volume": _as_float(structure.volume),
        }
        lattice_metadata = {
            "a": _as_float(lattice.a),
            "b": _as_float(lattice.b),
            "c": _as_float(lattice.c),
            "alpha": _as_float(lattice.alpha),
            "beta": _as_float(lattice.beta),
            "gamma": _as_float(lattice.gamma),
        }
        atomic_sites = [
            {
                "element": str(site.specie),
                "x": _as_float(site.frac_coords[0]),
                "y": _as_float(site.frac_coords[1]),
                "z": _as_float(site.frac_coords[2]),
            }
            for site in structure
        ]

        atomic_site_lines = [
            "atomic_sites",
            "element\tx\ty\tz",
            *[
                f"{site['element']}\t{site['x']}\t{site['y']}\t{site['z']}"
                for site in atomic_sites
            ],
        ]

        return [
            {
                "text": _format_metadata_block("crystal_overview", overview_metadata),
                "section": "crystal_overview",
                "file_type": "cif",
                "metadata": overview_metadata,
            },
            {
                "text": _format_metadata_block("lattice_parameters", lattice_metadata),
                "section": "lattice_parameters",
                "file_type": "cif",
                "metadata": lattice_metadata,
            },
            {
                "text": "\n".join(atomic_site_lines),
                "section": "atomic_sites",
                "file_type": "cif",
                "metadata": {"atomic_sites": atomic_sites},
            },
        ]
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to parse CIF file '{file_path}': {exc}") from exc

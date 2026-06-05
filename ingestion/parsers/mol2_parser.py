"""MOL2 parsing helpers backed by RDKit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors


def _fingerprint_array(mol: Chem.Mol) -> np.ndarray:
    fingerprint = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    array = np.zeros((2048,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fingerprint, array)
    return array


def _atom_coordinates(mol: Chem.Mol, atom_index: int) -> tuple[float, float, float]:
    if mol.GetNumConformers() == 0:
        return 0.0, 0.0, 0.0
    position = mol.GetConformer().GetAtomPosition(atom_index)
    return float(position.x), float(position.y), float(position.z)


def _format_metadata_block(title: str, metadata: dict[str, Any]) -> str:
    lines = [title]
    for key, value in metadata.items():
        lines.append(f"{key}: {value}")
    return "\n".join(lines)


def parse_mol2(file_path: str) -> list[dict]:
    """Parse a MOL2 file into molecular property, atom, and bond blocks."""
    try:
        path = Path(file_path)
        if not path.is_file():
            raise ValueError(f"MOL2 file does not exist: {file_path}")

        mol = Chem.MolFromMol2File(str(path), removeHs=False)
        if mol is None:
            raise ValueError(f"RDKit could not parse MOL2 file: {file_path}")

        smiles = Chem.MolToSmiles(mol)
        inchi = Chem.MolToInchi(mol)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        fingerprint = _fingerprint_array(mol)

        properties_metadata = {
            "smiles": smiles,
            "inchi": inchi,
            "formula": formula,
            "molecular_weight": float(Descriptors.MolWt(mol)),
            "atom_count": int(mol.GetNumAtoms()),
            "bond_count": int(mol.GetNumBonds()),
        }
        atom_table = []
        for atom in mol.GetAtoms():
            x, y, z = _atom_coordinates(mol, atom.GetIdx())
            atom_table.append(
                {
                    "index": int(atom.GetIdx()),
                    "symbol": atom.GetSymbol(),
                    "x": x,
                    "y": y,
                    "z": z,
                }
            )

        bond_table = [
            {
                "atom1": int(bond.GetBeginAtomIdx()),
                "atom2": int(bond.GetEndAtomIdx()),
                "bond_type": str(bond.GetBondType()),
            }
            for bond in mol.GetBonds()
        ]

        atom_lines = [
            "atom_table",
            "index\tsymbol\tx\ty\tz",
            *[
                f"{atom['index']}\t{atom['symbol']}\t{atom['x']}\t{atom['y']}\t{atom['z']}"
                for atom in atom_table
            ],
        ]
        bond_lines = [
            "bond_table",
            "atom1\tatom2\tbond_type",
            *[
                f"{bond['atom1']}\t{bond['atom2']}\t{bond['bond_type']}"
                for bond in bond_table
            ],
        ]

        common = {
            "file_type": "mol2",
            "smiles": smiles,
            "inchi": inchi,
            "formula": formula,
            "fingerprint": fingerprint,
        }

        return [
            {
                **common,
                "text": _format_metadata_block(
                    "molecular_properties", properties_metadata
                ),
                "section": "molecular_properties",
                "metadata": properties_metadata,
            },
            {
                **common,
                "text": "\n".join(atom_lines),
                "section": "atom_table",
                "metadata": {"atoms": atom_table},
            },
            {
                **common,
                "text": "\n".join(bond_lines),
                "section": "bond_table",
                "metadata": {"bonds": bond_table},
            },
        ]
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to parse MOL2 file '{file_path}': {exc}") from exc

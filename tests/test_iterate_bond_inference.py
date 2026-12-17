"""Experimental Iterate XYZ perception checked against explicit structures."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from chemsmart.io.molecules.structure import Molecule
from chemsmart.jobs.iterate.iterate import (
    CleanupPlanner,
    MolecularFragment,
    bond_table,
    execute_cleanup,
)


def _xyz_input(tmp_path, smiles):
    reference = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(reference, randomSeed=42) == 0
    path = tmp_path / "input.xyz"
    path.write_text(Chem.MolToXYZBlock(reference))
    molecule = Molecule.from_filepath(str(path))
    return reference, molecule, path


@pytest.mark.parametrize(
    "smiles", ["C", "O", "C=C", "C#C", "c1ccccc1", "c1cc[nH]c1", "c1ncc[nH]1"]
)
def test_iterate_xyz_preserves_connectivity_and_chemical_identity(
    tmp_path, smiles
):
    reference, molecule, path = _xyz_input(tmp_path, smiles)
    before = molecule.positions.copy()
    fragment = MolecularFragment.from_molecule(molecule, file_path=path)
    assert fragment.molecule.chemical_symbols == [
        atom.GetSymbol() for atom in reference.GetAtoms()
    ]
    np.testing.assert_array_equal(fragment.molecule.positions, before)
    assert {tuple(sorted(edge)) for edge in fragment.graph.edges} == {
        tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
        for bond in reference.GetBonds()
    }
    assert all(
        order in (1, 2, 3) for _, _, order in bond_table(fragment.graph)
    )
    restored = fragment.to_rdkit()
    Chem.SanitizeMol(restored)
    assert Chem.MolToSmiles(restored) == Chem.MolToSmiles(reference)


@pytest.mark.parametrize(
    "smiles, symbol", [("c1cc[nH]c1", "N"), ("c1ncc[nH]1", "C")]
)
def test_iterate_xyz_heteroaromatic_cleanup_replaces_one_h(
    tmp_path, smiles, symbol
):
    reference, molecule, path = _xyz_input(tmp_path, smiles)
    atom = next(
        atom
        for atom in reference.GetAtoms()
        if atom.GetSymbol() == symbol
        and any(
            neighbor.GetSymbol() == "H" for neighbor in atom.GetNeighbors()
        )
    )
    index = atom.GetIdx() + 1
    hydrogen = next(
        n.GetIdx() + 1 for n in atom.GetNeighbors() if n.GetSymbol() == "H"
    )
    core = [a.GetIdx() + 1 for a in reference.GetAtoms() if a.IsInRing()]
    fragment = MolecularFragment.from_molecule(molecule, file_path=path)
    plan = CleanupPlanner(fragment, [{"index": index}], core).plan(index, 1)
    assert plan.removed_atoms == (hydrogen,)
    assert plan.removed_units == plan.added_units == 2
    processed, mapping = execute_cleanup(fragment, [plan], [index])
    assert set(core) <= mapping.keys()
    assert hydrogen not in mapping
    assert len(processed.molecule) == len(molecule) - 1


def test_iterate_xyz_charge_and_inference_failure_are_explicit(tmp_path):
    _, molecule, path = _xyz_input(tmp_path, "[NH4+]")
    molecule.charge = 1
    fragment = MolecularFragment.from_molecule(molecule, file_path=path)
    assert fragment.graph.nodes[0]["formal_charge"] == 1
    assert fragment.graph.graph["inference_charge"] == 1
    assert not fragment.graph.graph["charge_assumed"]
    molecule.charge = 0
    with pytest.raises(ValueError, match="rdDetermineBonds failed.*charge=0"):
        MolecularFragment.from_molecule(molecule, file_path=path)
    molecule.multiplicity = 2
    with pytest.raises(ValueError, match="only singlets"):
        MolecularFragment.from_molecule(molecule, file_path=path)


def test_iterate_xyz_overrides_remain_exact_and_cannot_add_edges(tmp_path):
    _, molecule, path = _xyz_input(tmp_path, "C")
    fragment = MolecularFragment.from_molecule(
        molecule, [{"atoms": [1, 2], "order": 1.5}], path
    )
    assert fragment.graph[0][1]["bond_order"] == 1.5
    assert (1, 2, 1.0) in fragment.graph.graph["original_bonds"]
    with pytest.raises(ValueError, match="overrides cannot create bonds"):
        MolecularFragment.from_molecule(
            molecule, [{"atoms": [2, 3], "order": 1}], path
        )


def test_iterate_sdf_aromatic_bonds_are_not_kekulized(tmp_path):
    reference, _, _ = _xyz_input(tmp_path, "c1ccccc1")
    path = tmp_path / "aromatic.sdf"
    path.write_text(Chem.MolToMolBlock(reference, kekulize=False) + "$$$$\n")
    molecule = Molecule.from_filepath(str(path))
    fragment = MolecularFragment.from_molecule(molecule, file_path=path)
    assert sum(o == 1.5 for _, _, o in bond_table(fragment.graph)) == 6

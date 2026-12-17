"""Explicit fragment graphs and exact, combination-local cleanup planning.

Atom indices in public plans/configuration are 1-based; graph nodes are 0-based.
All accounting uses integer half-bond units. No coordinates are inferred again
once a fragment has been loaded. Chemistry/embedding acceptance is separate
from the bond budget enforced here.
"""

import logging
from dataclasses import dataclass
from functools import lru_cache

import networkx as nx
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

from chemsmart.io.molecules.structure import Molecule
from chemsmart.utils.iterate import bond_order_units

logger = logging.getLogger(__name__)

BOND_TYPES = {
    1: Chem.BondType.SINGLE,
    1.5: Chem.BondType.AROMATIC,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
}


class InfeasibleCleanup(ValueError):
    """A valid configuration cannot balance this particular attachment sum."""


def _infer_xyz_graph(molecule):
    """Infer an XYZ's complete bond assignment within Iterate only.

    Store a Kekule assignment so exact cleanup counts use integer bonds.
    This conversion applies only to inferred XYZ orders, before overrides.
    This experimental path supports closed-shell molecules. An unspecified
    molecular charge is assumed to be zero and recorded in the graph.
    Inference failures are explicit; distance-only orders are not a fallback.
    """
    if molecule.multiplicity not in (None, 1):
        raise ValueError(
            "Iterate XYZ rdDetermineBonds currently supports only singlets; "
            "use an explicit SDF graph for an open-shell fragment."
        )
    charge = molecule.charge if molecule.charge is not None else 0
    if isinstance(charge, bool) or int(charge) != charge:
        raise ValueError("Iterate XYZ inference requires an integer charge.")
    editable = Chem.RWMol()
    for symbol in molecule.chemical_symbols:
        atom = Chem.Atom(symbol)
        atom.SetNoImplicit(True)
        editable.AddAtom(atom)
    rd_mol = editable.GetMol()
    conf = Chem.Conformer(len(molecule))
    for i, xyz in enumerate(molecule.positions):
        conf.SetAtomPosition(i, tuple(float(x) for x in xyz))
    rd_mol.AddConformer(conf)
    try:
        rdDetermineBonds.DetermineConnectivity(rd_mol)
        rdDetermineBonds.DetermineBondOrders(
            rd_mol, charge=int(charge), maxIterations=10000
        )
        aromatic_bonds = [
            (bond.GetBeginAtomIdx() + 1, bond.GetEndAtomIdx() + 1)
            for bond in rd_mol.GetBonds()
            if bond.GetIsAromatic()
        ]
        Chem.Kekulize(rd_mol, clearAromaticFlags=True)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(
            f"Iterate XYZ rdDetermineBonds failed (charge={charge}): {exc}. "
            "Check connectivity, explicit H and charge, or supply an SDF "
            "with explicit bonds. Overrides are applied after inference."
        ) from exc
    graph = nx.Graph()
    for atom in rd_mol.GetAtoms():
        graph.add_node(atom.GetIdx(), formal_charge=atom.GetFormalCharge())
    for bond in rd_mol.GetBonds():
        graph.add_edge(
            bond.GetBeginAtomIdx(),
            bond.GetEndAtomIdx(),
            bond_order=bond.GetBondTypeAsDouble(),
        )
    graph.graph.update(
        bond_source="rdDetermineBonds",
        inference_charge=int(charge),
        charge_assumed=molecule.charge is None,
        bond_representation="kekule",
        inferred_aromatic_bonds=aromatic_bonds,
    )
    logger.info(
        "Iterate XYZ rdDetermineBonds -> Kekule: charge=%s (%s)",
        charge,
        "assumed neutral" if molecule.charge is None else "from input",
    )
    return graph


@dataclass
class MolecularFragment:
    molecule: Molecule
    graph: nx.Graph

    @classmethod
    def from_molecule(cls, molecule, overrides=(), file_path=None):
        """Preserve SDF bonds; infer XYZ orders with rdDetermineBonds once."""
        if file_path and str(file_path).lower().endswith(".sdf"):
            supplier = Chem.SDMolSupplier(
                str(file_path), removeHs=False, sanitize=False
            )
            rd_mol = next(iter(supplier), None)
            if rd_mol is None:
                raise ValueError(
                    f"Cannot read explicit SDF graph: {file_path}"
                )
            if [a.GetSymbol() for a in rd_mol.GetAtoms()] != list(
                molecule.chemical_symbols
            ):
                raise ValueError(
                    "SDF atom order does not match loaded coordinates."
                )
            graph = nx.Graph()
            graph.add_nodes_from(range(len(molecule)))
            for atom in rd_mol.GetAtoms():
                graph.nodes[atom.GetIdx()][
                    "formal_charge"
                ] = atom.GetFormalCharge()
            for bond in rd_mol.GetBonds():
                graph.add_edge(
                    bond.GetBeginAtomIdx(),
                    bond.GetEndAtomIdx(),
                    bond_order=bond.GetBondTypeAsDouble(),
                )
        elif file_path and str(file_path).lower().endswith(".xyz"):
            graph = _infer_xyz_graph(molecule)
        else:
            graph = molecule.to_graph().copy()
        graph.graph["original_bonds"] = bond_table(graph)
        seen = set()
        for override in overrides:
            atoms = override["atoms"]
            if (
                len(atoms) != 2
                or any(
                    type(i) is not int or not 1 <= i <= len(molecule)
                    for i in atoms
                )
                or atoms[0] == atoms[1]
            ):
                raise ValueError(f"Invalid override atoms {atoms}.")
            a, b = sorted(i - 1 for i in atoms)
            if (a, b) in seen:
                raise ValueError(f"Duplicate override for bond {atoms}.")
            seen.add((a, b))
            if not graph.has_edge(a, b):
                raise ValueError(
                    f"Override atoms {atoms} are not bonded; overrides cannot create bonds."
                )
            bond_order_units(override["order"])
            graph[a][b]["bond_order"] = override["order"]
        for _, _, data in graph.edges(data=True):
            order = float(data.get("bond_order", 1))
            bond_order_units(order)
            data["bond_order"] = order
        return cls(molecule, graph)

    def to_rdkit(self):
        """Construct directly from the retained graph, including explicit H."""
        editable = Chem.RWMol()
        for i, symbol in enumerate(self.molecule.chemical_symbols):
            atom = Chem.Atom(symbol)
            atom.SetNoImplicit(True)
            atom.SetFormalCharge(self.graph.nodes[i].get("formal_charge", 0))
            editable.AddAtom(atom)
        for a, b, data in self.graph.edges(data=True):
            editable.AddBond(int(a), int(b), BOND_TYPES[data["bond_order"]])
        mol = editable.GetMol()
        conf = Chem.Conformer(len(self.molecule))
        for i, xyz in enumerate(self.molecule.positions):
            conf.SetAtomPosition(i, tuple(float(x) for x in xyz))
        mol.AddConformer(conf)
        mol.UpdatePropertyCache(strict=False)
        Chem.AssignStereochemistryFrom3D(mol, conf.GetId())
        Chem.AssignAtomChiralTagsFromStructure(mol, conf.GetId())
        Chem.FindPotentialStereoBonds(mol, cleanIt=True)
        return mol


@dataclass(frozen=True)
class Attachment:
    fragment: MolecularFragment
    skeleton_link_index: int
    substituent_link_index: int
    bond_order: int


def validate_analyzer_inputs(skeleton, attachments):
    """Validate explicit fragment and attachment inputs without inferring bonds."""
    if not isinstance(skeleton, MolecularFragment):
        raise TypeError("Skeleton must be a MolecularFragment.")
    if not isinstance(attachments, list):
        raise TypeError("Attachments must be a list of Attachment objects.")
    for item in attachments:
        if not isinstance(item, Attachment):
            raise TypeError("Each attachment must be an Attachment object.")
        if not isinstance(item.fragment, MolecularFragment):
            raise TypeError("Attachment fragment must be a MolecularFragment.")
        if type(item.bond_order) not in (
            int,
            float,
        ) or item.bond_order not in (1, 2, 3):
            raise ValueError("Attachment bond order must be 1, 2, or 3.")
        for index, size in (
            (item.skeleton_link_index, len(skeleton.molecule)),
            (item.substituent_link_index, len(item.fragment.molecule)),
        ):
            if type(index) is not int or not 1 <= index <= size:
                raise ValueError(
                    f"Invalid attachment index {index} for {size} atoms."
                )
    return skeleton, attachments


def assembly_graph(skeleton, attachments):
    graph = skeleton.graph.copy()
    offset = len(skeleton.molecule)
    for item in attachments:
        graph = nx.compose(
            graph,
            nx.relabel_nodes(
                item.fragment.graph,
                {i: i + offset for i in item.fragment.graph},
            ),
        )
        graph.add_edge(
            item.skeleton_link_index - 1,
            offset + item.substituent_link_index - 1,
            bond_order=item.bond_order,
        )
        offset += len(item.fragment.molecule)
    return graph


def bond_table(graph):
    return sorted(
        (int(min(a, b)) + 1, int(max(a, b)) + 1, float(d.get("bond_order", 1)))
        for a, b, d in graph.edges(data=True)
    )


@dataclass(frozen=True)
class Branch:
    start: int
    atoms: frozenset
    units: int
    rank: tuple


@dataclass(frozen=True)
class CleanupPlan:
    link_index: int
    starts: tuple
    removed_atoms: tuple
    initial_units: int
    added_units: int
    target_units: int
    removed_units: int

    def describe(self):
        return dict(
            link_index=self.link_index,
            starts=self.starts,
            removed_atoms=self.removed_atoms,
            initial=self.initial_units / 2,
            added=self.added_units / 2,
            target=self.target_units / 2,
            removed=self.removed_units / 2,
        )


class CleanupPlanner:
    """Validate manual branches once and cache exact deterministic subsets."""

    def __init__(self, fragment, links, skeleton_indices=None):
        self.fragment = fragment
        self.graph = fragment.graph
        self.links = {link["index"]: link for link in links}
        if not self.links or len(self.links) != len(links):
            raise ValueError("Link indices must be nonempty and unique.")
        all_indices = set(range(1, len(fragment.molecule) + 1))
        protected = set(skeleton_indices or ())
        if not set(self.links) <= all_indices or not protected <= all_indices:
            raise ValueError("Link or skeleton indices out of bounds.")
        if protected and not set(self.links) <= protected:
            raise ValueError("skeleton_indices must contain all link indices.")
        self.protected = protected | set(self.links)
        self.candidates = {}
        self.cache = {}
        for index, config in self.links.items():
            mandatory = config.get("remove_branch_starts", [])
            preferred = config.get("preferred_remove_branch_starts", [])
            if mandatory and preferred:
                raise ValueError("Removal lists are mutually exclusive.")
            if config.get("skip_cleanup") and (mandatory or preferred):
                raise ValueError(
                    f"Link {index}: skip_cleanup conflicts with removal lists {mandatory or preferred}."
                )
            for starts in (mandatory, preferred):
                if len(starts) != len(set(starts)):
                    raise ValueError(f"Link {index}: duplicate branch starts.")
                branches = [self._branch(index, start) for start in starts]
                occupied = set()
                for branch in branches:
                    if occupied.intersection(branch.atoms):
                        raise ValueError(
                            f"Link {index}: overlapping manual candidates."
                        )
                    occupied.update(branch.atoms)
            candidates = []
            for neighbor in self.graph.neighbors(index - 1):
                try:
                    candidates.append(self._branch(index, int(neighbor) + 1))
                except ValueError:
                    continue
            self.candidates[index] = sorted(candidates, key=lambda b: b.rank)

    def _branch(self, index, start):
        prefix = f"Link {index}, branch start {start}"
        if (
            type(start) is not int
            or start == index
            or start - 1 not in self.graph
        ):
            raise ValueError(f"{prefix}: invalid branch start.")
        if not self.graph.has_edge(index - 1, start - 1):
            raise ValueError(f"{prefix}: atoms are not bonded.")
        graph = self.graph.copy()
        graph.remove_edge(index - 1, start - 1)
        component = {
            int(i) + 1 for i in nx.node_connected_component(graph, start - 1)
        }
        if index in component:
            raise ValueError(
                f"{prefix}: cannot separate branch (ring/alternative path)."
            )
        if component & self.protected:
            raise ValueError(
                f"{prefix}: branch contains protected skeleton or other link atoms {sorted(component & self.protected)}."
            )
        z = Chem.GetPeriodicTable().GetAtomicNumber(
            self.fragment.molecule.chemical_symbols[start - 1]
        )
        units = bond_order_units(
            float(self.graph[index - 1][start - 1].get("bond_order", 1))
        )
        return Branch(
            start, frozenset(component), units, (len(component), z, start)
        )

    def plan(self, index, added_order):
        if (
            type(added_order) not in (int, float)
            or added_order < 0
            or not float(added_order).is_integer()
        ):
            raise ValueError(
                "Total attachment bond order must be a nonnegative integer."
            )
        added = int(added_order * 2)
        key = (index, added)
        if key not in self.cache:
            try:
                self.cache[key] = self._plan(index, added)
            except InfeasibleCleanup as exc:
                self.cache[key] = str(exc)
        result = self.cache[key]
        if isinstance(result, str):
            raise InfeasibleCleanup(result)
        return result

    def target_units(self, index):
        target = self.links[index].get("target_bond_order_sum")
        if target is None:
            symbol = self.fragment.molecule.chemical_symbols[index - 1]
            target = Chem.GetPeriodicTable().GetDefaultValence(symbol)
            if target < 0:
                raise ValueError(
                    f"Link {index}: no RDKit default valence; specify a skeleton target or use a prepared substituent with skip_cleanup."
                )
        return bond_order_units(target, target=True)

    def _plan(self, index, added):
        config = self.links[index]
        initial = sum(
            bond_order_units(float(d.get("bond_order", 1)))
            for _, _, d in self.graph.edges(index - 1, data=True)
        )
        target = self.target_units(index)
        required = initial + added - target
        prefix = f"Link {index}: initial {initial / 2} + added {added / 2} - target {target / 2} requires removal {required / 2}"
        if required < 0:
            raise InfeasibleCleanup(
                prefix + "; deleting cannot fill a deficit."
            )
        if config.get("skip_cleanup"):
            if required:
                raise InfeasibleCleanup(
                    prefix + "; skip_cleanup preserves all atoms."
                )
            return CleanupPlan(index, (), (), initial, added, target, 0)
        candidates = self.candidates[index]
        must = set(config.get("remove_branch_starts", ()))
        mandatory = [b for b in candidates if b.start in must]
        remainder = required - sum(b.units for b in mandatory)
        if remainder < 0:
            raise InfeasibleCleanup(
                prefix + "; mandatory branches release too much."
            )
        occupied = frozenset().union(*(b.atoms for b in mandatory))
        preferred = set(config.get("preferred_remove_branch_starts", ()))
        optional = sorted(
            (b for b in candidates if b.start not in must),
            key=lambda b: (b.start not in preferred, b.rank),
        )
        suffix = [0] * (len(optional) + 1)
        for i in range(len(optional) - 1, -1, -1):
            suffix[i] = suffix[i + 1] + optional[i].units

        @lru_cache(None)
        def choose(i, remaining, used):
            if remaining == 0:
                return ()
            if i == len(optional) or remaining < 0 or remaining > suffix[i]:
                return None
            branch = optional[i]
            if not used.intersection(branch.atoms):
                tail = choose(
                    i + 1, remaining - branch.units, used | branch.atoms
                )
                if tail is not None:
                    return (branch,) + tail
            return choose(i + 1, remaining, used)

        selected = choose(0, remainder, occupied)
        if selected is None:
            raise InfeasibleCleanup(prefix + "; no exact legal branch subset.")
        selected = mandatory + list(selected)
        removed = sorted(set().union(*(b.atoms for b in selected)))
        return CleanupPlan(
            index,
            tuple(b.start for b in selected),
            tuple(removed),
            initial,
            added,
            target,
            required,
        )


def execute_cleanup(fragment, plans, protected_links=()):
    """Apply a set of plans once; return the remapped explicit fragment."""
    removed = set()
    for plan in plans:
        atoms = set(plan.removed_atoms)
        if removed & atoms:
            raise InfeasibleCleanup(
                f"Removal plans overlap at atoms {sorted(removed & atoms)}."
            )
        if atoms & set(protected_links):
            raise InfeasibleCleanup("Removal plan deletes another link atom.")
        removed.update(atoms)
    keep = [i for i in range(len(fragment.molecule)) if i + 1 not in removed]
    if not keep:
        raise InfeasibleCleanup("Cleanup would remove all atoms.")
    mapping = {old + 1: new + 1 for new, old in enumerate(keep)}
    mol = fragment.molecule
    processed = Molecule(
        symbols=[mol.chemical_symbols[i] for i in keep],
        positions=mol.positions[keep],
        charge=mol.charge,
        multiplicity=mol.multiplicity,
        frozen_atoms=(
            None
            if mol.frozen_atoms is None
            else [mol.frozen_atoms[i] for i in keep]
        ),
    )
    graph = nx.relabel_nodes(
        fragment.graph.subgraph(keep).copy(),
        {i: mapping[i + 1] - 1 for i in keep},
    )
    return MolecularFragment(processed, graph), mapping

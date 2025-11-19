"""
PyTorch Geometric Data Utilities for LigandMPNN

This module provides utilities to convert protein structures (PDB files)
into PyTorch Geometric Data objects compatible with the PyG-based models.

Key features:
- PDB parsing with ProDy
- k-NN graph construction
- Feature extraction (RBF distances, orientations, etc.)
- Conversion to PyG Data format
- Batch processing support
"""

import torch
import numpy as np
from torch_geometric.data import Data, Batch
from torch_geometric.utils import add_self_loops
from typing import Dict, List, Tuple, Optional
import warnings

try:
    import prody as pr
except ImportError:
    warnings.warn("ProDy not installed. PDB parsing will not work.")
    pr = None


# Amino acid vocabulary
AA_CODES = {
    'ALA': 0, 'CYS': 1, 'ASP': 2, 'GLU': 3, 'PHE': 4,
    'GLY': 5, 'HIS': 6, 'ILE': 7, 'LYS': 8, 'LEU': 9,
    'MET': 10, 'ASN': 11, 'PRO': 12, 'GLN': 13, 'ARG': 14,
    'SER': 15, 'THR': 16, 'VAL': 17, 'TRP': 18, 'TYR': 19,
    'UNK': 20  # Unknown/mask token
}

AA_3_TO_1 = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
    'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
    'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y',
    'UNK': 'X'
}

# Periodic table features for ligand atoms
ELEMENT_TO_INDEX = {
    'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'P': 15, 'S': 16,
    'CL': 17, 'BR': 35, 'I': 53, 'UNK': 0
}


def rbf_encoding(
    distances: torch.Tensor,
    D_min: float = 0.0,
    D_max: float = 20.0,
    D_count: int = 16
) -> torch.Tensor:
    """
    Radial Basis Function encoding of distances.

    Args:
        distances: Input distances [..., 1] or [...]
        D_min: Minimum distance
        D_max: Maximum distance
        D_count: Number of RBF centers

    Returns:
        RBF features [..., D_count]
    """
    D_mu = torch.linspace(D_min, D_max, D_count, device=distances.device)
    D_sigma = (D_max - D_min) / D_count

    if distances.dim() == 1 or distances.shape[-1] != 1:
        distances = distances.unsqueeze(-1)

    rbf = torch.exp(-((distances - D_mu) ** 2) / (2 * D_sigma ** 2))
    return rbf


def compute_virtual_cb(
    N: torch.Tensor,
    CA: torch.Tensor,
    C: torch.Tensor
) -> torch.Tensor:
    """
    Compute virtual Cb coordinates from backbone atoms.

    For Glycine (which has no Cb), we place a virtual Cb at a standard
    position relative to N, CA, C.

    Args:
        N: N atom coordinates [..., 3]
        CA: CA atom coordinates [..., 3]
        C: C atom coordinates [..., 3]

    Returns:
        Virtual Cb coordinates [..., 3]
    """
    # Vectors
    b = CA - N
    c = C - CA

    # Cross product
    a = torch.cross(b, c, dim=-1)

    # Normalize
    a = a / (torch.norm(a, dim=-1, keepdim=True) + 1e-8)
    b = b / (torch.norm(b, dim=-1, keepdim=True) + 1e-8)

    # Virtual Cb at standard position
    Cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA

    return Cb


def build_knn_graph(
    coords: torch.Tensor,
    k: int = 30,
    mask: Optional[torch.Tensor] = None,
    self_loops: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build a k-nearest neighbor graph based on coordinate distances.

    Args:
        coords: Coordinates [N, 3]
        k: Number of nearest neighbors
        mask: Valid node mask [N] (1 = valid, 0 = invalid)
        self_loops: Whether to include self loops

    Returns:
        edge_index: Edge connectivity [2, E]
        edge_distances: Edge distances [E]
    """
    N = coords.shape[0]

    # Compute pairwise distances
    dists = torch.cdist(coords, coords)  # [N, N]

    # Mask invalid nodes
    if mask is not None:
        mask_2d = mask.unsqueeze(0) * mask.unsqueeze(1)
        dists = dists.masked_fill(~mask_2d.bool(), float('inf'))

    # Get k nearest neighbors
    k_actual = min(k, N - 1) if not self_loops else min(k, N)
    topk_dists, topk_indices = torch.topk(dists, k_actual, dim=1, largest=False)

    # Build edge index
    src = torch.arange(N, device=coords.device).unsqueeze(1).expand(-1, k_actual)
    dst = topk_indices

    edge_index = torch.stack([src.reshape(-1), dst.reshape(-1)], dim=0)
    edge_distances = topk_dists.reshape(-1)

    # Remove infinite distances (invalid edges)
    valid_edges = ~torch.isinf(edge_distances)
    edge_index = edge_index[:, valid_edges]
    edge_distances = edge_distances[valid_edges]

    return edge_index, edge_distances


def compute_backbone_orientations(
    N: torch.Tensor,
    CA: torch.Tensor,
    C: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute local reference frame vectors from backbone atoms.

    Args:
        N: N atom coordinates [N, 3]
        CA: CA atom coordinates [N, 3]
        C: C atom coordinates [N, 3]

    Returns:
        e1: First basis vector [N, 3]
        e2: Second basis vector [N, 3]
        e3: Third basis vector [N, 3]
    """
    # Primary direction: CA to C
    e1 = C - CA
    e1 = e1 / (torch.norm(e1, dim=-1, keepdim=True) + 1e-8)

    # Secondary direction: CA to N
    v = N - CA
    v = v / (torch.norm(v, dim=-1, keepdim=True) + 1e-8)

    # Orthogonal basis
    e3 = torch.cross(e1, v, dim=-1)
    e3 = e3 / (torch.norm(e3, dim=-1, keepdim=True) + 1e-8)

    e2 = torch.cross(e3, e1, dim=-1)

    return e1, e2, e3


def compute_edge_features(
    edge_index: torch.Tensor,
    coords_dict: Dict[str, torch.Tensor],
    orientations: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
) -> torch.Tensor:
    """
    Compute edge features from backbone coordinates.

    Args:
        edge_index: Edge connectivity [2, E]
        coords_dict: Dictionary with 'N', 'CA', 'C', 'O', 'Cb' coordinates [N, 3]
        orientations: Optional precomputed orientations (e1, e2, e3)

    Returns:
        Edge features [E, edge_dim]
    """
    src, dst = edge_index

    # Backbone atom types
    atom_types = ['N', 'CA', 'C', 'O', 'Cb']
    edge_features = []

    # 1. RBF encoding of distances between all atom pairs
    for atom_i in atom_types:
        for atom_j in atom_types:
            coords_i = coords_dict[atom_i][src]  # [E, 3]
            coords_j = coords_dict[atom_j][dst]  # [E, 3]

            dists = torch.norm(coords_i - coords_j, dim=-1)  # [E]
            rbf = rbf_encoding(dists, D_min=2.0, D_max=22.0, D_count=16)  # [E, 16]

            edge_features.append(rbf)

    # 2. Positional encoding (residue index difference)
    # This would require residue indices, so we'll skip for now
    # In practice, you would add this from the Data object

    # Concatenate all features
    edge_features = torch.cat(edge_features, dim=-1)  # [E, 25*16 = 400]

    return edge_features


def compute_node_features(
    coords_dict: Dict[str, torch.Tensor],
    sequence: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    Compute node features from backbone coordinates.

    Args:
        coords_dict: Dictionary with 'N', 'CA', 'C', 'O', 'Cb' coordinates [N, 3]
        sequence: Optional amino acid sequence [N]

    Returns:
        Node features [N, node_dim]
    """
    N = coords_dict['CA'].shape[0]

    # Compute orientations
    e1, e2, e3 = compute_backbone_orientations(
        coords_dict['N'],
        coords_dict['CA'],
        coords_dict['C']
    )

    # Concatenate orientation vectors as node features
    node_features = torch.cat([e1, e2, e3], dim=-1)  # [N, 9]

    # Add more geometric features if needed
    # For now, we'll pad to match expected dimensions

    return node_features


def parse_pdb(
    pdb_path: str,
    parse_ligands: bool = True,
    chains_to_design: Optional[List[str]] = None
) -> Dict[str, torch.Tensor]:
    """
    Parse a PDB file and extract relevant features.

    Args:
        pdb_path: Path to PDB file
        parse_ligands: Whether to parse ligand atoms
        chains_to_design: List of chain IDs to include (None = all)

    Returns:
        Dictionary with:
            - coords_N: N atom coordinates [L, 3]
            - coords_CA: CA atom coordinates [L, 3]
            - coords_C: C atom coordinates [L, 3]
            - coords_O: O atom coordinates [L, 3]
            - sequence: Amino acid sequence [L]
            - chain_ids: Chain identifiers [L]
            - residue_indices: Residue numbers [L]
            - ligand_coords: Ligand atom coordinates [M, 3] (if parse_ligands)
            - ligand_elements: Ligand atom elements [M] (if parse_ligands)
    """
    if pr is None:
        raise ImportError("ProDy is required for PDB parsing. Install with: pip install prody")

    # Parse PDB with ProDy
    structure = pr.parsePDB(pdb_path)

    # Get protein atoms
    protein = structure.select('protein')
    if protein is None:
        raise ValueError(f"No protein atoms found in {pdb_path}")

    # Filter by chains if specified
    if chains_to_design is not None:
        chain_str = ' or '.join([f'chain {c}' for c in chains_to_design])
        protein = protein.select(chain_str)

    # Get CA atoms to determine residue positions
    ca_atoms = protein.select('name CA')
    if ca_atoms is None:
        raise ValueError("No CA atoms found")

    n_residues = ca_atoms.numAtoms()

    # Extract backbone coordinates
    coords_N = np.zeros((n_residues, 3))
    coords_CA = np.zeros((n_residues, 3))
    coords_C = np.zeros((n_residues, 3))
    coords_O = np.zeros((n_residues, 3))
    sequence = []
    chain_ids = []
    residue_indices = []

    for i, ca in enumerate(ca_atoms):
        residue = ca.getResidue()

        # Get residue info
        resname = residue.getResname()
        chain_id = residue.getChid()
        resnum = residue.getResnum()

        # Get backbone atoms
        n_atom = residue.select('name N')
        ca_atom = residue.select('name CA')
        c_atom = residue.select('name C')
        o_atom = residue.select('name O')

        # Store coordinates
        coords_N[i] = n_atom.getCoords()[0] if n_atom is not None else [0, 0, 0]
        coords_CA[i] = ca_atom.getCoords()[0] if ca_atom is not None else [0, 0, 0]
        coords_C[i] = c_atom.getCoords()[0] if c_atom is not None else [0, 0, 0]
        coords_O[i] = o_atom.getCoords()[0] if o_atom is not None else [0, 0, 0]

        # Store sequence
        seq_idx = AA_CODES.get(resname, AA_CODES['UNK'])
        sequence.append(seq_idx)
        chain_ids.append(chain_id)
        residue_indices.append(resnum)

    # Convert to tensors
    result = {
        'coords_N': torch.tensor(coords_N, dtype=torch.float32),
        'coords_CA': torch.tensor(coords_CA, dtype=torch.float32),
        'coords_C': torch.tensor(coords_C, dtype=torch.float32),
        'coords_O': torch.tensor(coords_O, dtype=torch.float32),
        'sequence': torch.tensor(sequence, dtype=torch.long),
        'chain_ids': chain_ids,
        'residue_indices': residue_indices,
    }

    # Compute virtual Cb
    result['coords_Cb'] = compute_virtual_cb(
        result['coords_N'],
        result['coords_CA'],
        result['coords_C']
    )

    # Parse ligands if requested
    if parse_ligands:
        ligand = structure.select('not protein and not water')
        if ligand is not None and ligand.numAtoms() > 0:
            result['ligand_coords'] = torch.tensor(
                ligand.getCoords(),
                dtype=torch.float32
            )
            elements = [ELEMENT_TO_INDEX.get(e, 0) for e in ligand.getElements()]
            result['ligand_elements'] = torch.tensor(elements, dtype=torch.long)

    return result


def pdb_to_pyg_data(
    pdb_data: Dict[str, torch.Tensor],
    k_neighbors: int = 30,
    include_ligands: bool = True
) -> Data:
    """
    Convert parsed PDB data to PyTorch Geometric Data object.

    Args:
        pdb_data: Dictionary from parse_pdb()
        k_neighbors: Number of nearest neighbors for graph construction
        include_ligands: Whether to include ligand features

    Returns:
        PyG Data object with node and edge features
    """
    # Extract coordinates
    coords_dict = {
        'N': pdb_data['coords_N'],
        'CA': pdb_data['coords_CA'],
        'C': pdb_data['coords_C'],
        'O': pdb_data['coords_O'],
        'Cb': pdb_data['coords_Cb']
    }

    # Build k-NN graph based on CA distances
    edge_index, edge_distances = build_knn_graph(
        coords_dict['CA'],
        k=k_neighbors,
        self_loops=False
    )

    # Compute node features
    node_features = compute_node_features(coords_dict, pdb_data['sequence'])

    # Compute edge features
    edge_features = compute_edge_features(edge_index, coords_dict)

    # Create PyG Data object
    data = Data(
        x=node_features,
        edge_index=edge_index,
        edge_attr=edge_features,
        seq=pdb_data['sequence'],
        pos=coords_dict['CA'],  # Use CA as reference position
        coords_N=coords_dict['N'],
        coords_CA=coords_dict['CA'],
        coords_C=coords_dict['C'],
        coords_O=coords_dict['O'],
        coords_Cb=coords_dict['Cb']
    )

    # Add ligand features if requested
    if include_ligands and 'ligand_coords' in pdb_data:
        # Compute distances from each residue to nearest ligand atoms
        ligand_coords = pdb_data['ligand_coords']
        ca_coords = coords_dict['CA']

        # For each residue, find k nearest ligand atoms
        dists = torch.cdist(ca_coords, ligand_coords)  # [N, M]
        k_ligand = min(16, ligand_coords.shape[0])
        nearest_dists, nearest_indices = torch.topk(
            dists, k_ligand, dim=1, largest=False
        )

        data.ligand_coords = ligand_coords
        data.ligand_elements = pdb_data['ligand_elements']
        data.ligand_nearest_dists = nearest_dists
        data.ligand_nearest_indices = nearest_indices

    return data


def collate_pyg_data(data_list: List[Data]) -> Batch:
    """
    Collate multiple PyG Data objects into a batch.

    Args:
        data_list: List of PyG Data objects

    Returns:
        Batched PyG Data object
    """
    return Batch.from_data_list(data_list)


class ProteinGraphDataset:
    """
    Dataset wrapper for protein structures.

    This class provides an interface to load protein structures from
    PDB files and convert them to PyG Data objects.
    """

    def __init__(
        self,
        pdb_paths: List[str],
        k_neighbors: int = 30,
        include_ligands: bool = True
    ):
        """
        Args:
            pdb_paths: List of paths to PDB files
            k_neighbors: Number of nearest neighbors for graph
            include_ligands: Whether to include ligand features
        """
        self.pdb_paths = pdb_paths
        self.k_neighbors = k_neighbors
        self.include_ligands = include_ligands

    def __len__(self) -> int:
        return len(self.pdb_paths)

    def __getitem__(self, idx: int) -> Data:
        """Load and process a single protein structure."""
        pdb_path = self.pdb_paths[idx]

        # Parse PDB
        pdb_data = parse_pdb(
            pdb_path,
            parse_ligands=self.include_ligands
        )

        # Convert to PyG Data
        data = pdb_to_pyg_data(
            pdb_data,
            k_neighbors=self.k_neighbors,
            include_ligands=self.include_ligands
        )

        return data


def sequence_to_fasta(
    sequence: torch.Tensor,
    chain_id: str = 'A',
    description: str = 'Designed sequence'
) -> str:
    """
    Convert a sequence tensor to FASTA format.

    Args:
        sequence: Amino acid indices [L]
        chain_id: Chain identifier
        description: Sequence description

    Returns:
        FASTA format string
    """
    # Reverse lookup for AA codes
    idx_to_aa = {v: k for k, v in AA_CODES.items()}

    # Convert to 1-letter codes
    seq_str = ''.join([
        AA_3_TO_1.get(idx_to_aa.get(idx.item(), 'UNK'), 'X')
        for idx in sequence
    ])

    # Format as FASTA
    fasta = f">{description} chain {chain_id}\n"
    # Wrap at 80 characters
    for i in range(0, len(seq_str), 80):
        fasta += seq_str[i:i+80] + '\n'

    return fasta


if __name__ == '__main__':
    print("PyTorch Geometric Data Utilities for LigandMPNN")
    print("=" * 50)

    # Example: Create synthetic data
    print("\nCreating synthetic protein graph...")

    n_residues = 100
    coords_N = torch.randn(n_residues, 3) * 10
    coords_CA = torch.randn(n_residues, 3) * 10
    coords_C = torch.randn(n_residues, 3) * 10
    coords_O = torch.randn(n_residues, 3) * 10
    sequence = torch.randint(0, 20, (n_residues,))

    pdb_data = {
        'coords_N': coords_N,
        'coords_CA': coords_CA,
        'coords_C': coords_C,
        'coords_O': coords_O,
        'sequence': sequence,
        'chain_ids': ['A'] * n_residues,
        'residue_indices': list(range(1, n_residues + 1))
    }

    # Compute virtual Cb
    pdb_data['coords_Cb'] = compute_virtual_cb(
        coords_N, coords_CA, coords_C
    )

    # Convert to PyG Data
    data = pdb_to_pyg_data(pdb_data, k_neighbors=30, include_ligands=False)

    print(f"Number of nodes: {data.num_nodes}")
    print(f"Number of edges: {data.num_edges}")
    print(f"Node feature shape: {data.x.shape}")
    print(f"Edge feature shape: {data.edge_attr.shape}")
    print(f"Sequence shape: {data.seq.shape}")

    # Test FASTA conversion
    fasta = sequence_to_fasta(sequence, chain_id='A', description='Test sequence')
    print(f"\nFASTA format (first 200 chars):")
    print(fasta[:200])

    print("\n✓ Data utilities test passed!")

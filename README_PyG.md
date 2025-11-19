# LigandMPNN with PyTorch Geometric

A clean, modular implementation of LigandMPNN using PyTorch Geometric for protein sequence design.

## Overview

This implementation provides a clearer, more maintainable version of LigandMPNN using standard PyTorch Geometric abstractions. The refactored code maintains the same core architecture while improving readability and extensibility.

### Key Improvements

- **🎯 Clear Abstractions**: Uses `MessagePassing` base class instead of custom gather operations
- **📦 Modular Design**: Separate, well-documented layers that can be easily modified
- **🔧 Standard Format**: Compatible with PyG ecosystem (Data, Batch, DataLoader)
- **📚 Better Documentation**: Comprehensive type hints and docstrings
- **🧪 Tutorial Notebook**: Complete guide with examples and visualizations

## Installation

### Requirements

```bash
pip install torch torch-geometric prody numpy biopython matplotlib
```

Or use the provided requirements:

```bash
pip install -r requirements.txt
pip install torch-geometric  # Add PyG
```

### Verify Installation

```python
python model_pyg.py  # Should print test results
python data_pyg.py   # Should print test results
```

## Quick Start

### 1. Load and Process a Protein Structure

```python
from data_pyg import parse_pdb, pdb_to_pyg_data

# Parse PDB file
pdb_data = parse_pdb("inputs/1BC8.pdb", parse_ligands=True)

# Convert to PyG Data object
data = pdb_to_pyg_data(pdb_data, k_neighbors=30)

print(f"Nodes: {data.num_nodes}, Edges: {data.num_edges}")
```

### 2. Initialize and Run Model

```python
from model_pyg import ProteinMPNN_PyG
import torch

# Initialize model
model = ProteinMPNN_PyG(
    node_features=9,
    edge_features=400,
    hidden_dim=128,
    num_encoder_layers=3,
    num_decoder_layers=3
)

# Move to GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
data = data.to(device)

# Run forward pass
model.eval()
with torch.no_grad():
    output = model(data, return_embeddings=True)

print(f"Logits shape: {output['logits'].shape}")
```

### 3. Design New Sequences

```python
# Sample sequences autoregressively
with torch.no_grad():
    result = model.sample(data, temperature=0.1)

# Convert to readable format
from data_pyg import sequence_to_fasta
fasta = sequence_to_fasta(result['seq'].cpu(), chain_id='A')
print(fasta)
```

### 4. Work with Ligands

```python
from model_pyg import LigandMPNN_PyG

# Initialize LigandMPNN
ligand_model = LigandMPNN_PyG(
    node_features=9,
    edge_features=400,
    ligand_features=64,
    hidden_dim=128,
    atom_context_num=16
)

# Add ligand features to data
# (assuming data has ligand_coords from parse_pdb)
if hasattr(data, 'ligand_coords'):
    # Create ligand features (simplified)
    ligand_features = torch.randn(data.num_nodes, 64)
    data.ligand_features = ligand_features

    # Design with ligand context
    with torch.no_grad():
        result = ligand_model.sample(data, temperature=0.1)
```

## Architecture

### Model Components

```
ProteinMPNN_PyG
├── Embeddings
│   ├── W_v: Node feature projection
│   ├── W_e: Edge feature projection
│   └── W_s: Sequence embedding
├── Encoder
│   └── EncoderLayer (×3)
│       ├── ProteinMPNNMessagePassing (forward)
│       └── ProteinMPNNMessagePassing (backward)
├── Decoder
│   └── DecoderLayer (×3)
│       ├── Self-attention
│       └── Cross-attention to encoder
└── Output
    └── W_out: Amino acid logits
```

### Message Passing Layer

```python
class ProteinMPNNMessagePassing(MessagePassing):
    def forward(x, edge_index, edge_attr):
        # 1. Update edges
        edge_attr' = W_edge([x_i, x_j, edge_attr])

        # 2. Pass messages
        messages = W_node([x_i, x_j, edge_attr'])

        # 3. Aggregate and update nodes
        x' = aggregate(messages)

        return x', edge_attr'
```

### Graph Construction

Proteins are represented as k-nearest neighbor graphs:
- **Nodes**: Residues (amino acids)
- **Edges**: k nearest neighbors by Cα distance
- **Node features**: Local reference frames from backbone atoms
- **Edge features**: RBF-encoded distances between all backbone atom pairs

## Data Format

### PyG Data Object Structure

```python
data = Data(
    # Core attributes
    x=[N, 9],              # Node features (orientation vectors)
    edge_index=[2, E],     # Edge connectivity (COO format)
    edge_attr=[E, 400],    # Edge features (RBF distances)
    seq=[N],               # Amino acid sequence indices
    pos=[N, 3],            # CA atom positions

    # Additional coordinates
    coords_N=[N, 3],       # N atom coordinates
    coords_CA=[N, 3],      # CA atom coordinates
    coords_C=[N, 3],       # C atom coordinates
    coords_O=[N, 3],       # O atom coordinates
    coords_Cb=[N, 3],      # Virtual Cb coordinates

    # Ligand information (optional)
    ligand_coords=[M, 3],          # Ligand atom coordinates
    ligand_elements=[M],           # Ligand atom elements
    ligand_features=[N, 64],       # Per-residue ligand context
)
```

### Batch Processing

```python
from data_pyg import collate_pyg_data

# Create list of Data objects
data_list = [
    pdb_to_pyg_data(parse_pdb(path))
    for path in pdb_paths
]

# Create batch
batch = collate_pyg_data(data_list)

# Process batch
with torch.no_grad():
    output = model(batch)
```

## Tutorial Notebook

For a comprehensive guide with examples and visualizations, see **`tutorial_pyg.ipynb`**.

The notebook covers:
1. Introduction to LigandMPNN and PyTorch Geometric
2. Loading and visualizing protein structures
3. Creating PyG Data objects
4. Running the model and interpreting outputs
5. Sequence design with temperature sampling
6. Working with ligands and molecular context
7. Batch processing multiple proteins
8. Advanced topics: confidence estimation, attention analysis

## Comparison with Original Implementation

| Aspect | Original | PyG Implementation |
|--------|----------|-------------------|
| Graph construction | Custom k-NN with `torch.topk` | Same (compatible) |
| Message passing | Custom `gather_nodes/edges` | `MessagePassing` base class |
| Edge format | `[B, L, k, features]` | `[2, E]` COO format |
| Batching | Custom padding | PyG `Batch` object |
| Modularity | Monolithic layers | Composable components |
| Documentation | Minimal | Comprehensive |
| Type hints | No | Yes |
| PyG compatibility | No | Yes |

## API Reference

### Model Classes

#### `ProteinMPNN_PyG`

```python
ProteinMPNN_PyG(
    node_features: int = 128,
    edge_features: int = 128,
    hidden_dim: int = 128,
    num_encoder_layers: int = 3,
    num_decoder_layers: int = 3,
    vocab_size: int = 21,
    dropout: float = 0.1
)
```

**Methods:**
- `forward(data, return_embeddings=False)`: Forward pass
- `sample(data, temperature=0.1, return_logits=False)`: Autoregressive sampling

#### `LigandMPNN_PyG`

Extends `ProteinMPNN_PyG` with ligand context.

```python
LigandMPNN_PyG(
    ...,  # Same as ProteinMPNN_PyG
    ligand_features: int = 64,
    atom_context_num: int = 16
)
```

### Data Utilities

#### `parse_pdb`

```python
parse_pdb(
    pdb_path: str,
    parse_ligands: bool = True,
    chains_to_design: Optional[List[str]] = None
) -> Dict[str, torch.Tensor]
```

Parse PDB file and extract features.

#### `pdb_to_pyg_data`

```python
pdb_to_pyg_data(
    pdb_data: Dict[str, torch.Tensor],
    k_neighbors: int = 30,
    include_ligands: bool = True
) -> Data
```

Convert parsed PDB data to PyG Data object.

#### `sequence_to_fasta`

```python
sequence_to_fasta(
    sequence: torch.Tensor,
    chain_id: str = 'A',
    description: str = 'Designed sequence'
) -> str
```

Convert sequence tensor to FASTA format.

## Examples

### Example 1: Basic Sequence Design

```python
from data_pyg import parse_pdb, pdb_to_pyg_data, sequence_to_fasta
from model_pyg import ProteinMPNN_PyG
import torch

# Load protein
pdb_data = parse_pdb("inputs/1BC8.pdb")
data = pdb_to_pyg_data(pdb_data, k_neighbors=30)

# Initialize model
model = ProteinMPNN_PyG()
model.eval()

# Design sequence
with torch.no_grad():
    result = model.sample(data, temperature=0.1)

# Export
fasta = sequence_to_fasta(result['seq'])
print(fasta)
```

### Example 2: Batch Processing

```python
from data_pyg import ProteinGraphDataset, collate_pyg_data
from torch.utils.data import DataLoader

# Create dataset
pdb_paths = ["inputs/1BC8.pdb", "inputs/2MBP.pdb"]
dataset = ProteinGraphDataset(pdb_paths, k_neighbors=30)

# Create dataloader
loader = DataLoader(
    dataset,
    batch_size=2,
    collate_fn=collate_pyg_data
)

# Process batch
for batch in loader:
    with torch.no_grad():
        output = model(batch)
    print(f"Processed {batch.num_graphs} proteins")
```

### Example 3: Temperature Comparison

```python
temperatures = [0.05, 0.1, 0.3, 0.5, 1.0]

for temp in temperatures:
    result = model.sample(data, temperature=temp)
    avg_prob = torch.exp(result['log_probs']).mean()
    print(f"T={temp}: avg_prob={avg_prob:.4f}")
```

### Example 4: Ligand-Conditioned Design

```python
from model_pyg import LigandMPNN_PyG

# Load protein-ligand complex
pdb_data = parse_pdb("inputs/complex.pdb", parse_ligands=True)
data = pdb_to_pyg_data(pdb_data, k_neighbors=30, include_ligands=True)

# Create ligand features (simplified example)
if hasattr(data, 'ligand_nearest_dists'):
    ligand_features = data.ligand_nearest_dists
    # Pad/truncate to 64 dimensions
    if ligand_features.shape[1] < 64:
        padding = torch.zeros(data.num_nodes, 64 - ligand_features.shape[1])
        ligand_features = torch.cat([ligand_features, padding], dim=1)
    else:
        ligand_features = ligand_features[:, :64]

    data.ligand_features = ligand_features

# Design with ligand context
ligand_model = LigandMPNN_PyG()
with torch.no_grad():
    result = ligand_model.sample(data, temperature=0.1)
```

## Testing

Run tests to verify the implementation:

```bash
# Test model
python model_pyg.py

# Test data utilities
python data_pyg.py

# Expected output:
# ✓ PyG model implementation test passed!
# ✓ Data utilities test passed!
```

## Performance Considerations

### Memory Usage

- **Node features**: 9D per residue
- **Edge features**: 400D per edge (25 atom pairs × 16 RBF bins)
- **k-NN graph**: ~30 edges per node
- **Example**: 100-residue protein ≈ 1.2 MB

### Optimization Tips

1. **Reduce k**: Use fewer neighbors (k=20 instead of 30)
2. **Lower precision**: Use `torch.float16` for inference
3. **Batch processing**: Process multiple proteins together
4. **Edge features**: Reduce RBF bins or atom pairs

```python
# Example: Reduced memory usage
model = ProteinMPNN_PyG(
    node_features=9,
    edge_features=200,  # Fewer features
    hidden_dim=64       # Smaller hidden dimension
)

# Use half precision
model = model.half()
data.x = data.x.half()
data.edge_attr = data.edge_attr.half()
```

## Contributing

Contributions are welcome! Areas for improvement:

1. **Feature extraction**: Add more geometric/chemical features
2. **Attention mechanisms**: Implement explicit attention layers
3. **Training scripts**: Add training loop and loss functions
4. **Evaluation metrics**: Sequence recovery, perplexity, etc.
5. **Visualization tools**: Better structure and graph visualization
6. **Side chain prediction**: Integrate side chain packing

## Citation

If you use this implementation, please cite the original LigandMPNN paper:

```bibtex
@article{dauparas2022robust,
  title={Robust deep learning--based protein sequence design using ProteinMPNN},
  author={Dauparas, Justas and Anishchenko, Ivan and Bennett, Nathaniel and Bai, Hua and Ragotte, Robert J and Milles, Lukas F and Wicky, Basile IM and Courbet, Alexis and de Haas, Rob J and Bethel, Neville and others},
  journal={Science},
  volume={378},
  number={6615},
  pages={49--56},
  year={2022},
  publisher={American Association for the Advancement of Science}
}
```

## License

This implementation follows the same license as the original LigandMPNN repository.

## Troubleshooting

### Common Issues

**Issue**: `ImportError: No module named 'prody'`
```bash
pip install prody
```

**Issue**: `RuntimeError: CUDA out of memory`
```python
# Reduce batch size or use CPU
device = torch.device('cpu')
```

**Issue**: `AssertionError: Node features shape mismatch`
```python
# Check that node_features matches the actual feature dimension
# Default: 9 (from orientation vectors)
model = ProteinMPNN_PyG(node_features=9, ...)
```

**Issue**: `ValueError: No protein atoms found in PDB`
```python
# Check PDB file format
# Ensure it contains ATOM records with standard residues
```

## Contact

For questions or issues:
- Open an issue on GitHub
- Check the tutorial notebook for examples
- Review the API reference above

---

**Happy protein designing with PyTorch Geometric! 🧬🔬**

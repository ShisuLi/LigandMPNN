# Migration Guide: Original LigandMPNN → PyTorch Geometric

This guide helps you migrate from the original LigandMPNN implementation to the PyTorch Geometric version.

## Quick Comparison

| Feature | Original | PyG Version |
|---------|----------|-------------|
| **Files** | `model_utils.py`, `data_utils.py` | `model_pyg.py`, `data_pyg.py` |
| **Graph Library** | Custom implementation | PyTorch Geometric |
| **Message Passing** | `gather_nodes/edges` | `MessagePassing` class |
| **Data Format** | Custom dictionaries | PyG `Data` objects |
| **Batching** | Manual padding | PyG `Batch` |
| **Documentation** | Minimal | Comprehensive |

## Key Conceptual Changes

### 1. Graph Representation

**Original:**
```python
# Edge index stored as neighbor list [B, L, k]
E_idx = torch.topk(-D, k, dim=-1).indices  # [B, L, k]

# Gather neighbors
h_neighbors = gather_nodes(h_V, E_idx)  # [B, L, k, hidden]
```

**PyG Version:**
```python
# Edge index in COO format [2, E]
edge_index = torch.stack([src, dst], dim=0)  # [2, E]

# Message passing handled automatically
class MyLayer(MessagePassing):
    def forward(self, x, edge_index):
        return self.propagate(edge_index, x=x)
```

### 2. Data Structure

**Original:**
```python
# Dictionary of tensors
protein_dict = {
    'X': coords,           # [B, L, 4, 3]
    'S': sequence,         # [B, L]
    'mask': mask,          # [B, L]
    'chain_mask': chain_mask,
    # ... many more keys
}
```

**PyG Version:**
```python
# PyG Data object
data = Data(
    x=node_features,       # [N, node_dim]
    edge_index=edges,      # [2, E]
    edge_attr=edge_features,  # [E, edge_dim]
    seq=sequence,          # [N]
    pos=positions,         # [N, 3]
    # ... cleaner structure
)
```

### 3. Model Forward Pass

**Original:**
```python
# Pass dictionary through model
logits, _ = model(
    X, S, mask, chain_mask, residue_idx, chain_encoding_all
)
```

**PyG Version:**
```python
# Pass PyG Data object
output = model(data)
logits = output['logits']
```

## Migration Examples

### Example 1: Loading Data

**Original:**
```python
from data_utils import parse_PDB, featurize

# Parse PDB
parsed_dict = parse_PDB(pdb_path)

# Featurize
feature_dict = featurize(
    parsed_dict,
    model_type='protein_mpnn',
    num_neighbors=48
)
```

**PyG Version:**
```python
from data_pyg import parse_pdb, pdb_to_pyg_data

# Parse PDB (similar output)
pdb_data = parse_pdb(pdb_path)

# Convert to PyG format
data = pdb_to_pyg_data(
    pdb_data,
    k_neighbors=30
)
```

### Example 2: Sampling Sequences

**Original:**
```python
from model_utils import ProteinMPNN

model = ProteinMPNN(...)
model.eval()

with torch.no_grad():
    sample_dict = model.sample(
        X=feature_dict['X'],
        randn_1=feature_dict['randn_1'],
        S_true=feature_dict['S'],
        chain_mask=feature_dict['chain_mask'],
        # ... many arguments
        temperature=0.1
    )

S_sample = sample_dict[0]  # Designed sequence
```

**PyG Version:**
```python
from model_pyg import ProteinMPNN_PyG

model = ProteinMPNN_PyG(...)
model.eval()

with torch.no_grad():
    result = model.sample(
        data=data,
        temperature=0.1
    )

seq = result['seq']  # Designed sequence
log_probs = result['log_probs']
```

### Example 3: Batch Processing

**Original:**
```python
# Manual batching with padding
batch_X = []
batch_S = []
batch_mask = []

for protein in proteins:
    # Pad to max length
    padded = pad_protein(protein, max_len)
    batch_X.append(padded['X'])
    batch_S.append(padded['S'])
    batch_mask.append(padded['mask'])

batch_X = torch.stack(batch_X)
batch_S = torch.stack(batch_S)
batch_mask = torch.stack(batch_mask)
```

**PyG Version:**
```python
from data_pyg import collate_pyg_data

# Automatic batching without padding
data_list = [process_protein(p) for p in proteins]
batch = collate_pyg_data(data_list)

# Process entire batch
output = model(batch)
```

## Feature Mapping

### Node Features

**Original (`ProteinFeatures._get_features`):**
- Computed on-the-fly during forward pass
- Includes backbone orientations, RBF distances
- Mixed with edge features

**PyG Version (`compute_node_features`):**
- Pre-computed and stored in `data.x`
- Separated from edge features
- More explicit and modular

### Edge Features

**Original:**
- Stored as `[B, L, k, edge_dim]`
- Accessed via gather operations

**PyG Version:**
- Stored as `[E, edge_dim]` where E = total edges
- Accessed via `edge_index` in COO format
- More memory efficient

## Performance Comparison

### Memory Usage

| Aspect | Original | PyG Version |
|--------|----------|-------------|
| Edge storage | `O(B × L × k × d)` | `O(E × d)` |
| Padding overhead | Per-batch max length | None |
| Batch flexibility | Fixed shapes | Variable sizes |

**Example:** 4 proteins with lengths [50, 80, 120, 100]

- **Original**: Pads all to 120 → 4 × 120 × 30 × 400 = 5.76M edge features
- **PyG**: Only actual edges → (50+80+120+100) × 30 × 400 = 4.2M edge features
- **Savings**: ~27% less memory

### Computational Performance

Both implementations have similar computational complexity:
- **Forward pass**: O(E × d²) where E = edges, d = hidden dim
- **Message passing**: Same number of operations
- **PyG**: May be slightly faster due to optimized sparse operations

## Common Pitfalls

### 1. Edge Index Format

**Wrong:**
```python
# Using neighbor list format
edge_index = torch.tensor([...])  # [B, L, k]
```

**Correct:**
```python
# Use COO format [2, E]
edge_index = torch.stack([src, dst], dim=0)  # [2, E]
```

### 2. Batch Processing

**Wrong:**
```python
# Manually stacking data
batch_x = torch.stack([d.x for d in data_list])  # Wrong!
```

**Correct:**
```python
# Use PyG's batching
from torch_geometric.data import Batch
batch = Batch.from_data_list(data_list)
```

### 3. Device Management

**Wrong:**
```python
# Moving individual tensors
data.x = data.x.to(device)
data.edge_index = data.edge_index.to(device)
# ... (tedious and error-prone)
```

**Correct:**
```python
# Move entire Data object
data = data.to(device)
```

## Backward Compatibility

### Using Original Checkpoints

The PyG implementation is **not directly compatible** with original checkpoints due to different layer names and structure. To use trained weights:

1. **Option A: Convert checkpoint**
   ```python
   # Load original checkpoint
   checkpoint = torch.load('original_checkpoint.pt')

   # Map layer names
   new_state_dict = {}
   for key, value in checkpoint['model_state_dict'].items():
       new_key = map_layer_name(key)  # Custom mapping function
       new_state_dict[new_key] = value

   # Load into PyG model
   model.load_state_dict(new_state_dict)
   ```

2. **Option B: Retrain with PyG**
   - Use the PyG architecture
   - Train from scratch or fine-tune
   - Benefits from cleaner code and better modularity

### Checkpoint Mapping Example

```python
def map_layer_name(old_key):
    """Map original layer names to PyG layer names."""
    mappings = {
        'W_v': 'W_v',
        'W_e': 'W_e',
        'W_s': 'W_s',
        'encoder_layers.0.dense.0.weight': 'encoder_layers.0.mp_forward.W_node.0.weight',
        # ... complete mapping
    }
    return mappings.get(old_key, old_key)
```

## Advantages of PyG Version

### 1. **Cleaner Code**
- Standard PyG abstractions
- Less boilerplate
- Easier to understand

### 2. **Better Documentation**
- Type hints throughout
- Comprehensive docstrings
- Tutorial notebook

### 3. **Modularity**
- Easy to swap layers
- Simple to add features
- Clear separation of concerns

### 4. **Ecosystem Integration**
- Compatible with PyG utilities
- Works with PyG DataLoaders
- Integrates with PyG transforms

### 5. **Memory Efficiency**
- No padding overhead
- Sparse tensor support
- Better batch handling

## When to Use Each Version

### Use Original Version If:
- ✅ You have trained checkpoints to load
- ✅ You need exact reproducibility of published results
- ✅ You're already familiar with the codebase

### Use PyG Version If:
- ✅ Starting a new project
- ✅ Want cleaner, more maintainable code
- ✅ Need better documentation
- ✅ Want to integrate with PyG ecosystem
- ✅ Prefer modern best practices

## Gradual Migration Strategy

If you want to migrate an existing project:

1. **Phase 1: Parallel testing**
   - Keep both implementations
   - Test PyG version on small examples
   - Compare outputs

2. **Phase 2: Data pipeline**
   - Switch to PyG data format first
   - Keep original model for now
   - Write converters if needed

3. **Phase 3: Model migration**
   - Port model to PyG version
   - Transfer or retrain weights
   - Validate on test set

4. **Phase 4: Full adoption**
   - Remove original code
   - Update documentation
   - Train new models with PyG

## Example: Side-by-Side Usage

```python
# Compare outputs from both implementations
from model_utils import ProteinMPNN as OriginalModel
from model_pyg import ProteinMPNN_PyG as PyGModel

# Load same structure
pdb_path = "inputs/1BC8.pdb"

# Original pipeline
original_data = parse_PDB_original(pdb_path)
original_features = featurize_original(original_data)
original_output = original_model(original_features)

# PyG pipeline
pdb_data = parse_pdb(pdb_path)
pyg_data = pdb_to_pyg_data(pdb_data)
pyg_output = pyg_model(pyg_data)

# Compare
print(f"Original logits shape: {original_output.shape}")
print(f"PyG logits shape: {pyg_output['logits'].shape}")
```

## FAQ

**Q: Will PyG version produce identical results to the original?**

A: The architecture is equivalent, but random initialization and sampling order may differ. With the same weights and random seed, outputs should be very close (within numerical precision).

**Q: Can I load original checkpoints into PyG models?**

A: Not directly. You need to map layer names and potentially adjust dimensions. See "Backward Compatibility" section above.

**Q: Is PyG version faster?**

A: Slightly faster in most cases due to optimized sparse operations and no padding overhead, but the difference is modest.

**Q: Does PyG version support all original features?**

A: The core architecture is complete. Some advanced features (e.g., tied positions, custom masks) may need adaptation.

**Q: Should I retrain my model?**

A: If possible, yes. The PyG version provides cleaner code for training loops and better modularity for experiments.

## Support

For migration help:
1. Check the tutorial notebook (`tutorial_pyg.ipynb`)
2. Review example script (`example_pyg.py`)
3. Read API documentation in `README_PyG.md`
4. Open an issue on GitHub

---

**Happy migrating! 🚀**

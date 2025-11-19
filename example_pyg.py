#!/usr/bin/env python3
"""
Example script demonstrating the PyTorch Geometric implementation of LigandMPNN.

This script shows how to:
1. Load a protein structure from PDB
2. Convert it to a PyG Data object
3. Run the model for sequence design
4. Export results

Usage:
    python example_pyg.py --pdb inputs/1BC8.pdb --output output_design.fasta

Requirements:
    pip install torch torch-geometric prody numpy
"""

import argparse
import sys
from pathlib import Path

try:
    import torch
    from model_pyg import ProteinMPNN_PyG, LigandMPNN_PyG
    from data_pyg import parse_pdb, pdb_to_pyg_data, sequence_to_fasta
except ImportError as e:
    print(f"Error: {e}")
    print("\nPlease install required packages:")
    print("  pip install torch torch-geometric prody numpy")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="LigandMPNN PyG - Protein Sequence Design"
    )
    parser.add_argument(
        '--pdb',
        type=str,
        required=True,
        help='Path to input PDB file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='designed_sequence.fasta',
        help='Output FASTA file path (default: designed_sequence.fasta)'
    )
    parser.add_argument(
        '--k-neighbors',
        type=int,
        default=30,
        help='Number of k-nearest neighbors for graph (default: 30)'
    )
    parser.add_argument(
        '--temperature',
        type=float,
        default=0.1,
        help='Sampling temperature (default: 0.1)'
    )
    parser.add_argument(
        '--num-samples',
        type=int,
        default=1,
        help='Number of sequences to design (default: 1)'
    )
    parser.add_argument(
        '--with-ligands',
        action='store_true',
        help='Use LigandMPNN with ligand context'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use (cuda/cpu, default: auto)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed for reproducibility'
    )

    args = parser.parse_args()

    # Set random seed if specified
    if args.seed is not None:
        torch.manual_seed(args.seed)

    # Check if input file exists
    if not Path(args.pdb).exists():
        print(f"Error: PDB file not found: {args.pdb}")
        sys.exit(1)

    print("=" * 60)
    print("LigandMPNN with PyTorch Geometric")
    print("=" * 60)

    # Step 1: Load and parse PDB
    print(f"\n[1/5] Loading PDB file: {args.pdb}")
    try:
        pdb_data = parse_pdb(
            args.pdb,
            parse_ligands=args.with_ligands
        )
    except Exception as e:
        print(f"Error parsing PDB: {e}")
        sys.exit(1)

    n_residues = len(pdb_data['sequence'])
    n_chains = len(set(pdb_data['chain_ids']))
    print(f"  ✓ Loaded {n_residues} residues from {n_chains} chain(s)")

    if args.with_ligands and 'ligand_coords' in pdb_data:
        n_ligand_atoms = pdb_data['ligand_coords'].shape[0]
        print(f"  ✓ Found {n_ligand_atoms} ligand atoms")

    # Step 2: Convert to PyG Data
    print(f"\n[2/5] Converting to PyG Data object (k={args.k_neighbors})")
    data = pdb_to_pyg_data(
        pdb_data,
        k_neighbors=args.k_neighbors,
        include_ligands=args.with_ligands
    )
    print(f"  ✓ Created graph with {data.num_nodes} nodes, {data.num_edges} edges")
    print(f"  ✓ Average degree: {data.num_edges / data.num_nodes:.2f}")

    # Step 3: Initialize model
    print(f"\n[3/5] Initializing model")
    if args.with_ligands and hasattr(data, 'ligand_coords'):
        print("  Using LigandMPNN with ligand context")
        model = LigandMPNN_PyG(
            node_features=data.x.shape[1],
            edge_features=data.edge_attr.shape[1],
            ligand_features=64,
            hidden_dim=128,
            num_encoder_layers=3,
            num_decoder_layers=3
        )

        # Create ligand features (simplified)
        if hasattr(data, 'ligand_nearest_dists'):
            ligand_features = data.ligand_nearest_dists
            if ligand_features.shape[1] < 64:
                padding = torch.zeros(
                    data.num_nodes,
                    64 - ligand_features.shape[1]
                )
                ligand_features = torch.cat([ligand_features, padding], dim=1)
            else:
                ligand_features = ligand_features[:, :64]
            data.ligand_features = ligand_features

    else:
        print("  Using ProteinMPNN (no ligand context)")
        model = ProteinMPNN_PyG(
            node_features=data.x.shape[1],
            edge_features=data.edge_attr.shape[1],
            hidden_dim=128,
            num_encoder_layers=3,
            num_decoder_layers=3
        )

    # Move to device
    device = torch.device(args.device)
    model = model.to(device)
    data = data.to(device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  ✓ Model initialized with {n_params:,} parameters")
    print(f"  ✓ Using device: {device}")

    # Step 4: Design sequences
    print(f"\n[4/5] Designing {args.num_samples} sequence(s) (T={args.temperature})")
    sequences = []

    with torch.no_grad():
        for i in range(args.num_samples):
            result = model.sample(data, temperature=args.temperature)
            sequences.append(result['seq'].cpu())

            avg_prob = torch.exp(result['log_probs']).mean().item()
            print(f"  Sample {i+1}/{args.num_samples}: avg_prob={avg_prob:.4f}")

    # Step 5: Export results
    print(f"\n[5/5] Exporting sequences to: {args.output}")

    with open(args.output, 'w') as f:
        for i, seq in enumerate(sequences):
            fasta = sequence_to_fasta(
                seq,
                chain_id='A',
                description=f'LigandMPNN_PyG design {i+1}/{args.num_samples} T={args.temperature}'
            )
            f.write(fasta)
            if i < args.num_samples - 1:
                f.write('\n')

    print(f"  ✓ Saved {args.num_samples} sequence(s)")

    # Summary statistics
    print("\n" + "=" * 60)
    print("Design Summary")
    print("=" * 60)

    # Get original sequence for comparison
    from data_pyg import AA_CODES, AA_3_TO_1
    idx_to_aa = {v: k for k, v in AA_CODES.items()}

    def seq_to_string(seq_tensor):
        return ''.join([
            AA_3_TO_1.get(idx_to_aa.get(idx.item(), 'UNK'), 'X')
            for idx in seq_tensor
        ])

    original_seq = seq_to_string(pdb_data['sequence'])
    designed_seq = seq_to_string(sequences[0])

    # Calculate sequence identity
    matches = sum(a == b for a, b in zip(original_seq, designed_seq))
    seq_identity = matches / len(original_seq) * 100

    print(f"Sequence length: {len(designed_seq)}")
    print(f"Sequence identity: {seq_identity:.2f}%")
    print(f"\nOriginal  (first 60): {original_seq[:60]}")
    print(f"Designed  (first 60): {designed_seq[:60]}")

    # Amino acid composition
    aa_types = set(designed_seq)
    print(f"\nUnique amino acids: {len(aa_types)}")
    print(f"Amino acid distribution: {dict(sorted([(aa, designed_seq.count(aa)) for aa in aa_types], key=lambda x: -x[1])[:5])}")

    print("\n✓ Done!")


if __name__ == '__main__':
    main()

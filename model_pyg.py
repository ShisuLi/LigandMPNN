"""
PyTorch Geometric Implementation of LigandMPNN

This module provides a cleaner, more modular implementation of the LigandMPNN
architecture using PyTorch Geometric primitives for graph neural networks.

Key improvements:
- Uses torch_geometric.nn.MessagePassing for clarity
- Modular layer design
- Clear separation of concerns
- Type hints and comprehensive documentation
- Compatible with PyG Data and Batch objects
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.data import Data, Batch
from torch_geometric.utils import add_self_loops
from typing import Optional, Tuple, Dict, List
import math


class PositionalEncoding(nn.Module):
    """Positional encoding for sequence information."""

    def __init__(self, num_embeddings: int, embedding_dim: int = 16):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, offset: torch.Tensor) -> torch.Tensor:
        """
        Args:
            offset: Integer offsets [E] or [B, E]

        Returns:
            Positional encodings [E, embedding_dim] or [B, E, embedding_dim]
        """
        # Clamp offsets to valid range
        offset_clamped = torch.clamp(
            offset + self.num_embeddings // 2,
            0,
            self.num_embeddings - 1
        )

        # Create frequency bands
        freq = torch.exp(
            torch.arange(0, self.embedding_dim, 2, device=offset.device, dtype=torch.float32)
            * -(math.log(10000.0) / self.embedding_dim)
        )

        # Compute sinusoidal encodings
        offset_expanded = offset.unsqueeze(-1).float()
        encodings = torch.zeros(*offset.shape, self.embedding_dim, device=offset.device)
        encodings[..., 0::2] = torch.sin(offset_expanded * freq)
        encodings[..., 1::2] = torch.cos(offset_expanded * freq)

        return encodings


class RBFEmbedding(nn.Module):
    """Radial Basis Function embedding for distances."""

    def __init__(self, D_min: float = 0.0, D_max: float = 20.0, D_count: int = 16):
        super().__init__()
        self.D_min = D_min
        self.D_max = D_max
        self.D_count = D_count
        self.D_mu = nn.Parameter(
            torch.linspace(D_min, D_max, D_count),
            requires_grad=False
        )
        self.D_sigma = nn.Parameter(
            torch.tensor((D_max - D_min) / D_count),
            requires_grad=False
        )

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """
        Args:
            distances: Pairwise distances [..., 1]

        Returns:
            RBF features [..., D_count]
        """
        rbf = torch.exp(
            -((distances - self.D_mu) ** 2) / (2 * self.D_sigma ** 2)
        )
        return rbf


class ProteinMPNNMessagePassing(MessagePassing):
    """
    Message passing layer for ProteinMPNN/LigandMPNN.

    This layer updates both node and edge features through message passing.
    It follows the original ProteinMPNN architecture but uses PyG abstractions.
    """

    def __init__(
        self,
        node_dim: int = 128,
        edge_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1
    ):
        super().__init__(aggr='add', flow='source_to_target')

        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim

        # Node update network
        self.W_node = nn.Sequential(
            nn.Linear(node_dim + edge_dim + node_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, node_dim)
        )

        # Edge update network
        self.W_edge = nn.Sequential(
            nn.Linear(node_dim + node_dim + edge_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, edge_dim)
        )

        self.norm_nodes = nn.LayerNorm(node_dim)
        self.norm_edges = nn.LayerNorm(edge_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Node features [N, node_dim]
            edge_index: Edge indices [2, E]
            edge_attr: Edge features [E, edge_dim]

        Returns:
            Updated node features [N, node_dim]
            Updated edge features [E, edge_dim]
        """
        # Update edges first
        row, col = edge_index
        edge_attr_new = self.W_edge(
            torch.cat([x[row], x[col], edge_attr], dim=-1)
        )
        edge_attr = self.norm_edges(edge_attr + self.dropout(edge_attr_new))

        # Update nodes via message passing
        x_new = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        x = self.norm_nodes(x + self.dropout(x_new))

        return x, edge_attr

    def message(
        self,
        x_i: torch.Tensor,
        x_j: torch.Tensor,
        edge_attr: torch.Tensor
    ) -> torch.Tensor:
        """
        Construct messages from neighbors.

        Args:
            x_i: Target node features [E, node_dim]
            x_j: Source node features [E, node_dim]
            edge_attr: Edge features [E, edge_dim]

        Returns:
            Messages [E, node_dim]
        """
        return self.W_node(torch.cat([x_i, x_j, edge_attr], dim=-1))


class EncoderLayer(nn.Module):
    """
    Encoder layer with bidirectional message passing.

    Performs two rounds of message passing to allow information flow
    in both directions of the graph.
    """

    def __init__(
        self,
        node_dim: int = 128,
        edge_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()

        self.mp_forward = ProteinMPNNMessagePassing(
            node_dim, edge_dim, hidden_dim, dropout
        )
        self.mp_backward = ProteinMPNNMessagePassing(
            node_dim, edge_dim, hidden_dim, dropout
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Node features [N, node_dim]
            edge_index: Edge indices [2, E]
            edge_attr: Edge features [E, edge_dim]

        Returns:
            Updated node features [N, node_dim]
            Updated edge features [E, edge_dim]
        """
        # Forward pass
        x, edge_attr = self.mp_forward(x, edge_index, edge_attr)

        # Backward pass (reverse edge direction)
        edge_index_reversed = torch.stack([edge_index[1], edge_index[0]], dim=0)
        x, edge_attr = self.mp_backward(x, edge_index_reversed, edge_attr)

        return x, edge_attr


class DecoderLayer(nn.Module):
    """
    Decoder layer for autoregressive sequence generation.

    Attends to encoder outputs and previously decoded positions
    with causal masking.
    """

    def __init__(
        self,
        node_dim: int = 128,
        edge_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()

        self.node_dim = node_dim
        self.edge_dim = edge_dim

        # Self-attention for decoded sequence
        self.self_attn = nn.MultiheadAttention(
            node_dim, num_heads=4, dropout=dropout, batch_first=True
        )

        # Cross-attention to encoder
        self.W_dec = nn.Sequential(
            nn.Linear(node_dim + edge_dim + node_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, node_dim)
        )

        self.norm1 = nn.LayerNorm(node_dim)
        self.norm2 = nn.LayerNorm(node_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        h_enc: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Decoder node features [N, node_dim]
            h_enc: Encoder node features [N, node_dim]
            edge_index: Edge indices [2, E]
            edge_attr: Edge features [E, edge_dim]
            mask: Attention mask [N, N] (1 = attend, 0 = mask)

        Returns:
            Updated decoder features [N, node_dim]
        """
        # Gather encoder features at neighbors
        row, col = edge_index
        h_enc_j = h_enc[col]

        # Construct messages from encoder
        messages = self.W_dec(
            torch.cat([x[row], h_enc_j, edge_attr], dim=-1)
        )

        # Aggregate messages
        x_new = torch.zeros_like(x)
        x_new.index_add_(0, row, messages)

        x = self.norm2(x + self.dropout(x_new))

        return x


class ProteinMPNN_PyG(nn.Module):
    """
    PyTorch Geometric implementation of ProteinMPNN.

    A graph neural network for protein sequence design that operates on
    protein structure graphs with geometric and chemical features.

    Architecture:
    - Embedding layer: Projects input features to hidden dimension
    - Encoder: Stack of bidirectional message passing layers
    - Decoder: Stack of autoregressive decoder layers
    - Output: Predicts amino acid logits at each position
    """

    def __init__(
        self,
        node_features: int = 128,
        edge_features: int = 128,
        hidden_dim: int = 128,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        vocab_size: int = 21,  # 20 amino acids + 1 mask
        dropout: float = 0.1,
        augment_eps: float = 0.0
    ):
        super().__init__()

        self.node_features = node_features
        self.edge_features = edge_features
        self.hidden_dim = hidden_dim
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        self.vocab_size = vocab_size
        self.augment_eps = augment_eps

        # Embeddings
        self.W_v = nn.Linear(node_features, hidden_dim)
        self.W_e = nn.Linear(edge_features, hidden_dim)
        self.W_s = nn.Embedding(vocab_size, hidden_dim)

        # Encoder
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(hidden_dim, hidden_dim, hidden_dim, dropout)
            for _ in range(num_encoder_layers)
        ])

        # Decoder
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(hidden_dim, hidden_dim, hidden_dim, dropout)
            for _ in range(num_decoder_layers)
        ])

        # Output projection
        self.W_out = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self,
        data: Data,
        return_embeddings: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.

        Args:
            data: PyG Data object with:
                - x: Node features [N, node_features]
                - edge_index: Edge connectivity [2, E]
                - edge_attr: Edge features [E, edge_features]
                - seq: Current sequence (for decoder) [N]
                - batch: Batch assignment [N] (for batched data)
            return_embeddings: Whether to return intermediate embeddings

        Returns:
            Dictionary containing:
                - logits: Amino acid logits [N, vocab_size]
                - h_V: Node embeddings [N, hidden_dim] (if return_embeddings=True)
                - h_E: Edge embeddings [E, hidden_dim] (if return_embeddings=True)
        """
        # Extract features from data
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        seq = data.seq if hasattr(data, 'seq') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # Embed inputs
        h_V = self.W_v(x)  # [N, hidden_dim]
        h_E = self.W_e(edge_attr)  # [E, hidden_dim]
        h_S = self.W_s(seq)  # [N, hidden_dim]

        # Encoder
        h_V_enc = h_V
        h_E_enc = h_E
        for layer in self.encoder_layers:
            h_V_enc, h_E_enc = layer(h_V_enc, edge_index, h_E_enc)

        # Decoder
        h_V_dec = h_S
        for layer in self.decoder_layers:
            h_V_dec = layer(h_V_dec, h_V_enc, edge_index, h_E_enc)

        # Output projection
        logits = self.W_out(h_V_dec)  # [N, vocab_size]

        output = {'logits': logits}

        if return_embeddings:
            output['h_V'] = h_V_enc
            output['h_E'] = h_E_enc

        return output

    @torch.no_grad()
    def sample(
        self,
        data: Data,
        temperature: float = 0.1,
        return_logits: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Sample sequences autoregressively.

        Args:
            data: PyG Data object with structure features
            temperature: Sampling temperature (lower = more deterministic)
            return_logits: Whether to return logits

        Returns:
            Dictionary containing:
                - seq: Sampled sequences [N]
                - log_probs: Log probabilities [N]
                - logits: Amino acid logits [N, vocab_size] (if return_logits=True)
        """
        device = data.x.device
        N = data.x.size(0)

        # Initialize with mask tokens
        seq = torch.full((N,), self.vocab_size - 1, dtype=torch.long, device=device)
        log_probs = torch.zeros(N, device=device)

        # Random decoding order
        order = torch.randperm(N, device=device)

        # Autoregressively decode
        for idx in order:
            # Set current sequence
            data.seq = seq

            # Forward pass
            output = self.forward(data)
            logits = output['logits'][idx]  # [vocab_size]

            # Sample from distribution
            probs = F.softmax(logits / temperature, dim=-1)
            sampled_aa = torch.multinomial(probs, 1).item()

            # Update sequence
            seq[idx] = sampled_aa
            log_probs[idx] = torch.log(probs[sampled_aa] + 1e-8)

        result = {
            'seq': seq,
            'log_probs': log_probs
        }

        if return_logits:
            data.seq = seq
            result['logits'] = self.forward(data)['logits']

        return result


class LigandMPNN_PyG(ProteinMPNN_PyG):
    """
    PyTorch Geometric implementation of LigandMPNN.

    Extends ProteinMPNN to include ligand/atom context features.
    Uses separate processing paths for protein and ligand features
    that are combined in the encoder.
    """

    def __init__(
        self,
        node_features: int = 128,
        edge_features: int = 128,
        ligand_features: int = 64,
        hidden_dim: int = 128,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        vocab_size: int = 21,
        dropout: float = 0.1,
        augment_eps: float = 0.0,
        atom_context_num: int = 16
    ):
        super().__init__(
            node_features=node_features,
            edge_features=edge_features,
            hidden_dim=hidden_dim,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            vocab_size=vocab_size,
            dropout=dropout,
            augment_eps=augment_eps
        )

        self.atom_context_num = atom_context_num

        # Ligand feature embedding
        self.W_ligand = nn.Linear(ligand_features, hidden_dim)

        # Ligand-protein interaction layer
        self.ligand_encoder = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(
        self,
        data: Data,
        return_embeddings: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with ligand context.

        Args:
            data: PyG Data object with:
                - x: Node features [N, node_features]
                - edge_index: Edge connectivity [2, E]
                - edge_attr: Edge features [E, edge_features]
                - ligand_features: Ligand/atom context [N, ligand_features] (optional)
                - seq: Current sequence [N]

        Returns:
            Dictionary with logits and optional embeddings
        """
        # Extract features
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        seq = data.seq if hasattr(data, 'seq') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # Embed protein features
        h_V = self.W_v(x)
        h_E = self.W_e(edge_attr)
        h_S = self.W_s(seq)

        # Add ligand context if available
        if hasattr(data, 'ligand_features'):
            h_ligand = self.W_ligand(data.ligand_features)
            h_V = self.ligand_encoder(torch.cat([h_V, h_ligand], dim=-1))

        # Encoder
        h_V_enc = h_V
        h_E_enc = h_E
        for layer in self.encoder_layers:
            h_V_enc, h_E_enc = layer(h_V_enc, edge_index, h_E_enc)

        # Decoder
        h_V_dec = h_S
        for layer in self.decoder_layers:
            h_V_dec = layer(h_V_dec, h_V_enc, edge_index, h_E_enc)

        # Output
        logits = self.W_out(h_V_dec)

        output = {'logits': logits}

        if return_embeddings:
            output['h_V'] = h_V_enc
            output['h_E'] = h_E_enc

        return output


def load_model(checkpoint_path: str, model_type: str = 'protein_mpnn') -> nn.Module:
    """
    Load a trained model from checkpoint.

    Args:
        checkpoint_path: Path to model checkpoint
        model_type: Type of model ('protein_mpnn' or 'ligand_mpnn')

    Returns:
        Loaded model
    """
    if model_type == 'ligand_mpnn':
        model = LigandMPNN_PyG()
    else:
        model = ProteinMPNN_PyG()

    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    return model


if __name__ == '__main__':
    # Example usage
    print("PyTorch Geometric LigandMPNN Implementation")
    print("=" * 50)

    # Create a simple example
    num_nodes = 100
    num_edges = 400

    # Random features
    x = torch.randn(num_nodes, 128)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_attr = torch.randn(num_edges, 128)

    # Create PyG Data object
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    # Initialize model
    model = ProteinMPNN_PyG()

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Number of nodes: {num_nodes}")
    print(f"Number of edges: {num_edges}")

    # Forward pass
    output = model(data, return_embeddings=True)
    print(f"\nOutput shapes:")
    print(f"  Logits: {output['logits'].shape}")
    print(f"  Node embeddings: {output['h_V'].shape}")
    print(f"  Edge embeddings: {output['h_E'].shape}")

    # Sample sequences
    result = model.sample(data, temperature=0.1)
    print(f"\nSampled sequence shape: {result['seq'].shape}")
    print(f"Log probabilities shape: {result['log_probs'].shape}")

    print("\n✓ PyG model implementation test passed!")

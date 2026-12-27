"""Dense graph networks for Flax."""

from .gat import GAT, GATLayer, attention_bytes
from .gcn import GCN, GCNLayer, normalize_adjacency

__all__ = [
    "GCN",
    "GCNLayer",
    "GAT",
    "GATLayer",
    "normalize_adjacency",
    "attention_bytes",
]

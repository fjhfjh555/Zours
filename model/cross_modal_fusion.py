"""
Cross-modal attention fusion module.

Enhanced from tFusion's Hadamard-product fusion to use real multi-head
cross-attention with gated residual connections.

Q = Host (query: "what context am I looking for?")
K = Flow (key: "what statistical patterns are available?")
V = Packet (value: "what raw sequential information is relevant?")
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class CrossModalAttention(nn.Module):
    """Multi-head cross-attention fusion across three modalities.

    Uses standard scaled dot-product attention:
        score = softmax(Q @ K^T / sqrt(d_k)) @ V

    Plus a learned gate for residual connection.
    """

    def __init__(self, d_model: int = 128, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # Projections for Q (host), K (flow), V (packet)
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

        # Gated residual: decides how much of attention vs original host to keep
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, z_pkt: torch.Tensor, z_flow: torch.Tensor,
                z_host: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_pkt:  [B, d_model] - packet encoder output
            z_flow: [B, d_model] - flow encoder output
            z_host: [B, d_model] - host encoder output
        Returns:
            [B, d_model] - fused representation
        """
        B = z_host.shape[0]
        d_model = z_host.shape[1]

        # Project to Q, K, V and add sequence dimension for attention
        Q = self.W_Q(z_host).unsqueeze(1)   # [B, 1, d_model]
        K = self.W_K(z_flow).unsqueeze(1)   # [B, 1, d_model]
        V = self.W_V(z_pkt).unsqueeze(1)    # [B, 1, d_model]

        # Reshape for multi-head
        Q = Q.view(B, 1, self.n_heads, self.d_k).transpose(1, 2)  # [B, h, 1, d_k]
        K = K.view(B, 1, self.n_heads, self.d_k).transpose(1, 2)  # [B, h, 1, d_k]
        V = V.view(B, 1, self.n_heads, self.d_k).transpose(1, 2)  # [B, h, 1, d_k]

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)  # [B, h, 1, 1]
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, V)  # [B, h, 1, d_k]

        # Reshape back
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, d_model)  # [B, d_model]
        attn_output = self.W_O(attn_output)

        # Gated residual connection
        g = self.gate(torch.cat([z_host, attn_output], dim=-1))  # [B, d_model]
        output = g * attn_output + (1 - g) * z_host

        return self.norm(output)


class HadamardFusion(nn.Module):
    """tFusion's original Hadamard-product fusion (for ablation comparison).

    score = softmax(Q * K / scale)
    output = Q + score * V
    """

    def __init__(self, d_model: int = 128, d_seq: int = 128,
                 d_nonseq: int = 6, d_interact: int = 12):
        super().__init__()
        self.seq_encoder = nn.Linear(d_seq, d_model)
        self.non_seq_encoder = nn.Linear(d_nonseq, d_model)
        self.interact_encoder = nn.Linear(d_interact, d_model)
        self.scale = 10.0

    def forward(self, z_pkt: torch.Tensor, z_flow: torch.Tensor,
                z_host: torch.Tensor) -> torch.Tensor:
        Q = self.interact_encoder(z_host) if z_host.shape[-1] != z_pkt.shape[-1] else z_host
        K = self.non_seq_encoder(z_flow) if z_flow.shape[-1] != z_pkt.shape[-1] else z_flow
        V = self.seq_encoder(z_pkt) if z_pkt.shape[-1] != z_pkt.shape[-1] else z_pkt

        score = F.softmax(Q * K / self.scale, dim=-1)
        return Q + score * V

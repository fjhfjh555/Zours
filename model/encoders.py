"""
Packet-level Transformer encoder.

Enhanced from tFusion's Trafformer:
- d_model: 100 -> 128
- n_layers: 1 -> 2
- attn_heads: 1 -> 4
- Uses pre-norm residual connections
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TimePositionalEmbedding(nn.Module):
    """Sinusoidal positional encoding using time positions."""

    def __init__(self, d_model: int, max_len: int = 200):
        super().__init__()
        pe = torch.zeros(max_len * 2, d_model)
        position = torch.arange(0, max_len * 2, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, time_pos: torch.Tensor) -> torch.Tensor:
        """Args: time_pos [B, L] int tensor -> [B, L, d_model]"""
        max_idx = self.pe.shape[0] - 1
        time_pos = time_pos.clamp(0, max_idx)  # Prevent index out of range
        B, L = time_pos.shape
        out = torch.stack([
            torch.index_select(self.pe, 0, time_pos[b]) for b in range(B)
        ], dim=0)
        return out


class MultiModalEmbedding(nn.Module):
    """Token embedding + time positional encoding for packet sequences."""

    def __init__(self, vocab_size: int = 4500, d_model: int = 128,
                 max_len: int = 100, dropout: float = 0.1):
        super().__init__()
        # +1 for [MASK] token at index vocab_size
        self.token_embedding = nn.Embedding(vocab_size + 1, d_model)
        self.position_encoding = TimePositionalEmbedding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)
        self.vocab_size = vocab_size  # original vocab size (mask token = vocab_size)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """
        Args: x_seq [B, L, 2] -> info_code=x_seq[:,:,0], time_pos=x_seq[:,:,1]
        Returns: [B, L, d_model]
        """
        info_code = x_seq[:, :, 0].long()      # [B, L]
        time_pos = x_seq[:, :, 1].long()        # [B, L]

        token_emb = self.token_embedding(info_code)      # [B, L, d_model]
        pos_emb = self.position_encoding(time_pos)        # [B, L, d_model]
        return self.dropout(token_emb + pos_emb)


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with scaled dot-product."""

    def __init__(self, n_heads: int = 4, d_model: int = 128, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args: x [B, L, d_model]
        Returns: [B, L, d_model]
        """
        B, L, D = x.shape

        Q = self.W_Q(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)  # [B, h, L, d_k]
        K = self.W_K(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)  # [B, h, L, L]
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)  # [B, h, L, d_k]
        out = out.transpose(1, 2).contiguous().view(B, L, D)  # [B, L, d_model]
        return self.W_O(out)


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block: LN -> Attention -> Residual -> LN -> FFN -> Residual."""

    def __init__(self, d_model: int = 128, n_heads: int = 4,
                 ffn_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(n_heads, d_model, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Args: x [B, L, d_model] -> [B, L, d_model]"""
        # Pre-norm attention with residual
        h = self.norm1(x)
        x = x + self.dropout(self.attn(h, mask))
        # Pre-norm FFN with residual
        h = self.norm2(x)
        x = x + self.ffn(h)
        return x


class PacketEncoder(nn.Module):
    """Transformer-based packet sequence encoder.

    Input:  [B, L, 2]  (info_code, time_pos per packet)
    Output: [B, d_model] (CLS token representation)
    """

    def __init__(self, vocab_size: int = 4500, d_model: int = 128,
                 n_layers: int = 2, n_heads: int = 4,
                 ffn_dim: int = 512, max_len: int = 100,
                 dropout: float = 0.1):
        super().__init__()
        self.embedding = MultiModalEmbedding(vocab_size, d_model, max_len, dropout)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ffn_dim, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x_seq: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args: x_seq [B, L, 2]
        Returns: [B, d_model] (CLS = first position output)
        """
        h = self.embedding(x_seq)  # [B, L, d_model]

        for block in self.transformer_blocks:
            h = block(h, mask)

        h = self.norm(h)

        # Extract CLS token (first position)
        cls_output = h[:, 0]  # [B, d_model]
        return cls_output

    def get_sequence_output(self, x_seq: torch.Tensor,
                            mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Get full sequence output (for masked prediction task).
        Returns: [B, L, d_model]
        """
        h = self.embedding(x_seq)
        for block in self.transformer_blocks:
            h = block(h, mask)
        return self.norm(h)

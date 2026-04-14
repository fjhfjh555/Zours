"""
Flow-level and Host-level MLP encoders.

FlowEncoder: 6-dim flow statistics -> d_model
HostEncoder: 12-dim interaction features -> d_model
"""
import torch
import torch.nn as nn


class FlowEncoder(nn.Module):
    """MLP encoder for flow-level statistical features.

    Input:  [B, 6]  (6 flow-level features)
    Output: [B, d_model]
    """

    def __init__(self, input_dim: int = 6, d_model: int = 128, dropout: float = 0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x [B, 6] -> [B, d_model]"""
        return self.encoder(x)


class HostEncoder(nn.Module):
    """MLP encoder for host interaction features.

    Input:  [B, 12]  (12 interaction features)
    Output: [B, d_model]
    """

    def __init__(self, input_dim: int = 12, d_model: int = 128, dropout: float = 0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x [B, 12] -> [B, d_model]"""
        return self.encoder(x)

"""
Output heads for AdvFusion.

- ProjectionHead: for contrastive learning (Stage 1 & 2)
- DetectionHead: for binary classification (Stage 3)
- EvasionDiscriminator: for evasion type prediction (Stage 2, auxiliary)
"""
import torch
import torch.nn as nn


class ProjectionHead(nn.Module):
    """Projection head for contrastive learning.

    Maps d_model -> projection_dim with a 2-layer MLP.
    Only used during pretraining; discarded for downstream tasks.
    """

    def __init__(self, d_model: int = 128, projection_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, projection_dim),
            nn.ReLU(),
            nn.Linear(projection_dim, projection_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x [B, d_model] -> [B, projection_dim]"""
        return self.net(x)


class DetectionHead(nn.Module):
    """Binary classification head for malicious traffic detection.

    Input:  [B, d_model]
    Output: [B, 2] (logits for benign/malicious)
    """

    def __init__(self, d_model: int = 128, hidden_dim: int = 64, n_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x [B, d_model] -> [B, n_classes]"""
        return self.net(x)


class EvasionDiscriminator(nn.Module):
    """Auxiliary head to discriminate evasion attack types.

    Input:  [B, d_model]
    Output: [B, n_attack_types] (logits)

    Used in Stage 2 to encourage the representation to encode
    evasion-relevant information.
    """

    def __init__(self, d_model: int = 128, hidden_dim: int = 64, n_types: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_types),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x [B, d_model] -> [B, n_types]"""
        return self.net(x)

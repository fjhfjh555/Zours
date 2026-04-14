"""
Loss functions for AdvFusion.

- InfoNCE contrastive loss (IP-based, from tFusion)
- Adversarial Contrastive Pretraining (ACP) loss (core innovation)
- Masked Packet Prediction (MPP) loss
- Cross-Modal Prediction (CMP) loss
- EWC regularization
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional


def cosine_similarity(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute cosine similarity between paired vectors.

    Args: a [B, D], b [B, D] -> [B]
    """
    return F.cosine_similarity(a, b, dim=-1, eps=eps)


def info_nce_loss(z: torch.Tensor, temperature: float = 0.07,
                  half: Optional[int] = None) -> torch.Tensor:
    """InfoNCE contrastive loss based on IP co-occurrence (from tFusion).

    Batch structure: first half shares same IP (positive pairs),
    second half has different IP (negative pairs).

    Args:
        z: [B, D] projected representations
        temperature: scaling temperature
        half: index separating positive/negative pairs
    Returns:
        Scalar loss
    """
    B = z.shape[0]
    if half is None:
        half = B // 2
    if half < 1:
        return torch.tensor(0.0, device=z.device)

    # Normalize
    z = F.normalize(z, dim=-1)

    # Cosine similarity matrix
    sim_matrix = torch.mm(z, z.t()) / temperature  # [B, B]

    loss = 0.0
    count = 0
    for i in range(half - 1):
        pos_sim = torch.exp(sim_matrix[i, i + 1])
        neg_sim = torch.exp(sim_matrix[i, i + half])
        loss += -torch.log(pos_sim / (pos_sim + neg_sim + 1e-8))
        count += 1

    return loss / max(count, 1)


def acp_loss(z_clean: torch.Tensor, z_evasion: torch.Tensor,
             z_benign: torch.Tensor, temperature: float = 0.07,
             hard_negative: bool = True) -> torch.Tensor:
    """Adversarial Contrastive Pretraining (ACP) loss.

    Core innovation: ensure clean malicious and evasion malicious
    representations are close, while both are far from benign.

    Args:
        z_clean: [B_mal, D] clean malicious projected representations
        z_evasion: [B_mal, D] evasion malicious projected representations
        z_benign: [B_ben, D] benign projected representations
        temperature: contrastive temperature
        hard_negative: whether to use hardest evasion as additional negative
    Returns:
        Scalar loss
    """
    # Normalize
    z_clean = F.normalize(z_clean, dim=-1)
    z_evasion = F.normalize(z_evasion, dim=-1)
    z_benign = F.normalize(z_benign, dim=-1)

    B_mal = z_clean.shape[0]
    B_ben = z_benign.shape[0]

    if B_mal == 0 or B_ben == 0:
        return torch.tensor(0.0, device=z_clean.device)

    # Positive similarity: clean malicious <-> evasion malicious
    pos_sim = torch.exp(torch.sum(z_clean * z_evasion, dim=-1) / temperature)  # [B_mal]

    # Negative similarities: clean malicious <-> benign
    neg_sim_matrix = torch.mm(z_clean, z_benign.t()) / temperature  # [B_mal, B_ben]
    neg_sim = torch.exp(neg_sim_matrix).sum(dim=-1)  # [B_mal]

    # Standard ACP loss
    loss = -torch.log(pos_sim / (pos_sim + neg_sim + 1e-8))

    # Hard negative mining: find hardest evasion (lowest similarity with clean)
    if hard_negative and B_mal > 1:
        # Compute pairwise similarities among malicious samples
        mal_sim = torch.mm(z_clean, z_evasion.t())  # [B_mal, B_mal]
        # For each clean sample, find the evasion sample that is hardest (lowest sim)
        hardest_idx = torch.argmin(mal_sim, dim=-1)  # [B_mal]
        z_hard = z_evasion[hardest_idx]  # [B_mal, D]
        hard_neg_sim = torch.exp(torch.sum(z_clean * z_hard, dim=-1) / temperature)

        # Loss with hard negative
        loss = -torch.log(pos_sim / (pos_sim + neg_sim + hard_neg_sim + 1e-8))

    return loss.mean()


def masked_prediction_loss(predictions: torch.Tensor,
                           targets: torch.Tensor,
                           mask: torch.Tensor) -> torch.Tensor:
    """Masked Packet Prediction (MPP) loss.

    Similar to BERT's MLM: predict masked packet tokens.

    Args:
        predictions: [B, L, vocab_size] predicted logits for each position
        targets: [B, L] target info_code indices
        mask: [B, L] binary mask (1 = masked position to predict)
    Returns:
        Scalar cross-entropy loss
    """
    B, L, V = predictions.shape

    # Flatten
    pred_flat = predictions.view(-1, V)        # [B*L, V]
    target_flat = targets.view(-1)              # [B*L]
    mask_flat = mask.view(-1).float()           # [B*L]

    loss_per_token = F.cross_entropy(pred_flat, target_flat, reduction='none')  # [B*L]
    masked_loss = (loss_per_token * mask_flat).sum() / (mask_flat.sum() + 1e-8)

    return masked_loss


def cross_modal_loss(z_seq: torch.Tensor, z_nonseq: torch.Tensor,
                     z_interact: torch.Tensor) -> torch.Tensor:
    """Cross-Modal Prediction (CMP) loss.

    Enforces alignment between modalities by ensuring
    representations from different modalities are predictive of each other.

    Args:
        z_seq: [B, d_model] packet encoder output
        z_nonseq: [B, d_model] flow encoder output
        z_interact: [B, d_model] host encoder output
    Returns:
        Scalar MSE loss
    """
    # Normalize
    z_seq = F.normalize(z_seq, dim=-1)
    z_nonseq = F.normalize(z_nonseq, dim=-1)
    z_interact = F.normalize(z_interact, dim=-1)

    # MSE between normalized representations
    loss = (
        F.mse_loss(z_seq, z_nonseq) +
        F.mse_loss(z_seq, z_interact) +
        F.mse_loss(z_nonseq, z_interact)
    ) / 3.0

    return loss


class EWC:
    """Elastic Weight Consolidation for preventing catastrophic forgetting.

    Computes Fisher Information Matrix at the end of a training stage,
    then penalizes deviations from the optimal parameters.
    """

    def __init__(self, model: nn.Module, device: str = 'cpu'):
        self.model = model
        self.device = device
        self.fisher: Dict[str, torch.Tensor] = {}
        self.optimal_params: Dict[str, torch.Tensor] = {}

    def compute_fisher(self, dataloader, n_samples: int = 500):
        """Compute Fisher Information Matrix on a dataset.

        Args:
            dataloader: provides batches of data
            n_samples: max number of samples to use
        """
        # Initialize Fisher to zeros
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.fisher[name] = torch.zeros_like(param, device=self.device)

        # Save optimal params
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.optimal_params[name] = param.data.clone()

        self.model.eval()
        count = 0

        for batch in dataloader:
            if count >= n_samples:
                break

            self.model.zero_grad()
            outputs = self.model(
                batch['seq'].to(self.device),
                batch['nonseq'].to(self.device),
                batch['interact'].to(self.device),
            )
            # Use classification loss for Fisher
            labels = batch['label'].to(self.device)
            loss = F.cross_entropy(outputs['logits'], labels)
            loss.backward()

            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    self.fisher[name] += (param.grad.data ** 2) * batch['seq'].shape[0]

            count += batch['seq'].shape[0]

        # Normalize
        for name in self.fisher:
            self.fisher[name] /= max(count, 1)

        self.model.train()

    def penalty(self) -> torch.Tensor:
        """Compute EWC penalty: Σ F_i * (θ_i - θ*_i)^2"""
        loss = torch.tensor(0.0, device=self.device)
        for name, param in self.model.named_parameters():
            if name in self.fisher and param.requires_grad:
                loss += (self.fisher[name] * (param - self.optimal_params[name]) ** 2).sum()
        return loss

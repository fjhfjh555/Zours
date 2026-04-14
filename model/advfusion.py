"""
AdvFusion: Adversarial-robust Multimodal Fusion model.

Complete model combining:
- PacketEncoder (Transformer on packet sequences)
- FlowEncoder (MLP on flow statistics)
- HostEncoder (MLP on interaction features)
- CrossModalAttention (Q=Host, K=Flow, V=Packet)
- ProjectionHead (contrastive learning)
- DetectionHead (binary classification)
- EvasionDiscriminator (auxiliary)
"""
import torch
import torch.nn as nn
from typing import Dict, Optional
from model.encoders import PacketEncoder
from model.flow_host_encoder import FlowEncoder, HostEncoder
from model.cross_modal_fusion import CrossModalAttention, HadamardFusion
from model.heads import ProjectionHead, DetectionHead, EvasionDiscriminator


class AdvFusion(nn.Module):
    """AdvFusion: Complete model for robust malicious traffic detection.

    Three-stage training:
        Stage 1: MAWI pretraining (projection head + contrastive loss)
        Stage 2: Adversarial contrastive pretraining (projection + evasion discriminator)
        Stage 3: Joint calibration (detection head + EWC)

    Inference:
        encode() -> fused representation [B, d_model]
        classify() -> logits [B, 2]
    """

    def __init__(self, config: Optional[Dict] = None):
        super().__init__()

        if config is None:
            config = {}

        d_model = config.get('d_model', 128)
        n_layers = config.get('n_layers', 2)
        n_heads = config.get('n_heads', 4)
        ffn_dim = config.get('ffn_dim', 512)
        dropout = config.get('dropout', 0.1)
        vocab_size = config.get('seq_vocab_size', 4500)
        max_len = config.get('max_len', 100)
        nonseq_dim = config.get('nonseq_feature_dim', 6)
        interact_dim = config.get('interact_feature_dim', 12)
        projection_dim = config.get('projection_dim', 128)
        n_attack_types = config.get('n_attack_types', 5)
        fusion_type = config.get('fusion_type', 'cross_attention')

        # --- Encoders ---
        self.packet_encoder = PacketEncoder(
            vocab_size=vocab_size, d_model=d_model,
            n_layers=n_layers, n_heads=n_heads,
            ffn_dim=ffn_dim, max_len=max_len, dropout=dropout
        )
        self.flow_encoder = FlowEncoder(input_dim=nonseq_dim, d_model=d_model, dropout=dropout)
        self.host_encoder = HostEncoder(input_dim=interact_dim, d_model=d_model, dropout=dropout)

        # --- Fusion ---
        if fusion_type == 'cross_attention':
            self.fusion = CrossModalAttention(d_model, n_heads, dropout)
        elif fusion_type == 'hadamard':
            self.fusion = HadamardFusion(d_model)
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")

        # --- Output heads ---
        self.projection_head = ProjectionHead(d_model, projection_dim)
        self.detection_head = DetectionHead(d_model)
        self.evasion_discriminator = EvasionDiscriminator(d_model, n_types=n_attack_types)

        # Store config
        self.d_model = d_model

    def encode(self, x_seq: torch.Tensor, x_nonseq: torch.Tensor,
               x_interact: torch.Tensor) -> torch.Tensor:
        """Encode inputs to fused representation.

        Args:
            x_seq: [B, L, 2] packet sequence features
            x_nonseq: [B, 6] flow statistical features
            x_interact: [B, 12] host interaction features
        Returns:
            [B, d_model] fused representation
        """
        z_pkt = self.packet_encoder(x_seq)        # [B, d_model]
        z_flow = self.flow_encoder(x_nonseq)       # [B, d_model]
        z_host = self.host_encoder(x_interact)     # [B, d_model]

        z_fused = self.fusion(z_pkt, z_flow, z_host)  # [B, d_model]
        return z_fused

    def project(self, z: torch.Tensor) -> torch.Tensor:
        """Project fused representation for contrastive learning.

        Args: z [B, d_model]
        Returns: [B, projection_dim]
        """
        return self.projection_head(z)

    def classify(self, z: torch.Tensor) -> torch.Tensor:
        """Classify fused representation.

        Args: z [B, d_model]
        Returns: [B, 2] logits
        """
        return self.detection_head(z)

    def discriminate_evasion(self, z: torch.Tensor) -> torch.Tensor:
        """Predict evasion attack type from representation.

        Args: z [B, d_model]
        Returns: [B, n_attack_types] logits
        """
        return self.evasion_discriminator(z)

    def forward(self, x_seq: torch.Tensor, x_nonseq: torch.Tensor,
                x_interact: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Full forward pass returning all outputs.

        Returns dict with keys: 'z_fused', 'z_projected', 'logits', 'evasion_logits'
        """
        z_fused = self.encode(x_seq, x_nonseq, x_interact)
        z_projected = self.project(z_fused)
        logits = self.classify(z_fused)
        evasion_logits = self.discriminate_evasion(z_fused)

        return {
            'z_fused': z_fused,
            'z_projected': z_projected,
            'logits': logits,
            'evasion_logits': evasion_logits,
        }

    def get_packet_sequence_output(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Get full packet sequence output for masked prediction task.

        Args: x_seq [B, L, 2]
        Returns: [B, L, d_model]
        """
        return self.packet_encoder.get_sequence_output(x_seq)

    def freeze_backbone(self):
        """Freeze encoder parameters for downstream evaluation."""
        for param in self.packet_encoder.parameters():
            param.requires_grad = False
        for param in self.flow_encoder.parameters():
            param.requires_grad = False
        for param in self.host_encoder.parameters():
            param.requires_grad = False
        for param in self.fusion.parameters():
            param.requires_grad = False

    def unfreeze_all(self):
        """Unfreeze all parameters."""
        for param in self.parameters():
            param.requires_grad = True

    def load_pretrained(self, checkpoint_path: str, strict: bool = True):
        """Load pretrained weights (e.g., from Stage 1 to Stage 2)."""
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        self.load_state_dict(state_dict, strict=strict)

    def save(self, path: str, optimizer=None, epoch: int = 0, **kwargs):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'epoch': epoch,
            **kwargs,
        }
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        torch.save(checkpoint, path)

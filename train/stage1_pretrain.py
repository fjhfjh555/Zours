"""
Stage 1: MAWI Unsupervised Multimodal Pretraining.

Objectives:
- Masked Packet Prediction (MPP)
- Cross-Modal Prediction (CMP)
- IP-based Contrastive Learning (IPC)

After this stage, the backbone should understand:
- Packet temporal patterns
- Flow statistical patterns
- Host context patterns
- Cross-modal relationships
"""
import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.common import load_config, set_seed, setup_logger, get_device, count_parameters
from data.dataset import MAWIDataset
from model.advfusion import AdvFusion
from loss.losses import info_nce_loss, masked_prediction_loss, cross_modal_loss


class MaskedPacketPredictor(nn.Module):
    """Prediction head for masked packet tokens.

    Maps d_model -> vocab_size for each position.
    """

    def __init__(self, d_model: int = 128, vocab_size: int = 4500):
        super().__init__()
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        return self.head(x)


def create_mask(batch_len: torch.Tensor, seq_len: int, mask_ratio: float = 0.15,
                device: torch.device = torch.device('cpu')) -> torch.Tensor:
    """Create random mask for MPP task.

    Args:
        batch_len: [B] original lengths of sequences
        seq_len: padded sequence length
        mask_ratio: fraction of tokens to mask
    Returns:
        mask [B, L] (1 = masked, 0 = not masked)
    """
    B = batch_len.shape[0]
    mask = torch.zeros(B, seq_len, device=device)

    for i in range(B):
        length = min(batch_len[i].item(), seq_len)
        n_mask = max(1, int(length * mask_ratio))
        mask_positions = torch.randperm(length)[:n_mask]
        mask[i, mask_positions] = 1.0

    return mask


def train_stage1(config_path: str = 'config/stage1_pretrain.yaml'):
    """Main training loop for Stage 1."""
    config = load_config(config_path)
    set_seed(42)

    device = get_device()
    logger = setup_logger('stage1', config.get('save', {}).get('log_dir', 'save/logs/stage1'))

    logger.info("=" * 60)
    logger.info("Stage 1: MAWI Unsupervised Multimodal Pretraining")
    logger.info(f"Device: {device}")
    logger.info("=" * 60)

    # --- Data ---
    mawi_dir = config['data']['mawi_dir']
    segment_len = config['data']['segment_len']
    logger.info(f"Loading MAWI data from: {mawi_dir}")

    mawi_dataset = MAWIDataset(
        json_dir=mawi_dir,
        segment_len=segment_len,
        pre_train_ratio=config['data']['pre_train_ratio'],
        contrast_batch_size=config['data']['contrast_batch_size'],
    )
    logger.info(f"MAWI samples loaded: {len(mawi_dataset)}")

    # --- Model ---
    model_config = config['model']
    model = AdvFusion(model_config).to(device)
    mpp_head = MaskedPacketPredictor(model_config['d_model'], model_config['seq_vocab_size']).to(device)

    n_params = count_parameters(model) + count_parameters(mpp_head)
    logger.info(f"Model parameters: {n_params:,}")
    logger.info(f"Model config: d_model={model_config['d_model']}, "
                f"layers={model_config['n_layers']}, heads={model_config['n_heads']}")

    # --- Optimizer ---
    train_cfg = config['training']
    optimizer = AdamW(
        list(model.parameters()) + list(mpp_head.parameters()),
        lr=train_cfg['lr'],
        weight_decay=train_cfg['weight_decay']
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=train_cfg['epochs'])

    # --- Loss weights ---
    loss_cfg = config['loss']
    mpp_w = loss_cfg['mpp_weight']
    cmp_w = loss_cfg['cmp_weight']
    ipc_w = loss_cfg['ipc_weight']

    # --- Training loop ---
    best_loss = float('inf')
    model_dir = config['save']['model_dir']
    os.makedirs(model_dir, exist_ok=True)

    for epoch in range(train_cfg['epochs']):
        model.train()
        mpp_head.train()
        epoch_losses = {'total': 0, 'mpp': 0, 'cmp': 0, 'ipc': 0}
        n_batches = 100  # Number of contrastive batches per epoch

        for batch_idx in range(n_batches):
            # Get contrastive batch
            batch = mawi_dataset.get_contrast_batch()
            seq = batch['seq'].to(device)
            nonseq = batch['nonseq'].to(device)
            interact = batch['interact'].to(device)
            lengths = batch['len'].to(device)

            B = seq.shape[0]

            # --- Forward ---
            outputs = model(seq, nonseq, interact)
            z_projected = outputs['z_projected']  # [B, proj_dim]

            # 1. MPP Loss: masked packet prediction
            mask = create_mask(lengths, segment_len, loss_cfg['mask_ratio'], device)

            # Replace masked positions with  target)
            vocab_size = model_config['seq_vocab_size']
            masked_seq = seq.clone()
            mask_bool = (mask > 0.5)
            masked_seq[:, :, 0] = masked_seq[:, :, 0].masked_fill(mask_bool, vocab_size)

            # Forward on masked sequence
            seq_output = model.get_packet_sequence_output(masked_seq)  # [B, L, d_model]
            mpp_preds = mpp_head(seq_output)  # [B, L, vocab_size]
            targets = seq[:, :, 0]  # original info_code as target
            l_mpp = masked_prediction_loss(mpp_preds, targets, mask)

            # 2. CMP Loss: cross-modal alignment
            z_pkt = model.packet_encoder(seq)
            z_flow = model.flow_encoder(nonseq)
            z_host = model.host_encoder(interact)
            l_cmp = cross_modal_loss(z_pkt, z_flow, z_host)

            # 3. IPC Loss: IP-based contrastive
            l_ipc = info_nce_loss(z_projected, temperature=loss_cfg['temperature'])

            # Total loss
            loss = mpp_w * l_mpp + cmp_w * l_cmp + ipc_w * l_ipc

            # --- Backward ---
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Track losses
            epoch_losses['total'] += loss.item()
            epoch_losses['mpp'] += l_mpp.item()
            epoch_losses['cmp'] += l_cmp.item()
            epoch_losses['ipc'] += l_ipc.item()

        scheduler.step()

        # Epoch summary
        avg_loss = epoch_losses['total'] / n_batches
        avg_mpp = epoch_losses['mpp'] / n_batches
        avg_cmp = epoch_losses['cmp'] / n_batches
        avg_ipc = epoch_losses['ipc'] / n_batches

        logger.info(
            f"Epoch {epoch + 1}/{train_cfg['epochs']} | "
            f"Total: {avg_loss:.4f} | MPP: {avg_mpp:.4f} | "
            f"CMP: {avg_cmp:.4f} | IPC: {avg_ipc:.4f} | "
            f"LR: {scheduler.get_last_lr()[0]:.6f}"
        )

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            model.save(os.path.join(model_dir, 'stage1_best.pt'),
                       optimizer=optimizer, epoch=epoch, loss=best_loss)
            logger.info(f"  -> New best model saved (loss={best_loss:.4f})")

    # Save final model
    model.save(os.path.join(model_dir, 'stage1_final.pt'), optimizer=optimizer,
               epoch=train_cfg['epochs'])
    logger.info(f"Stage 1 complete. Best loss: {best_loss:.4f}")
    logger.info(f"Models saved in: {model_dir}")

    return model


if __name__ == '__main__':
    train_stage1()

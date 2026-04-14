"""
Stage 2: Adversarial Contrastive Pretraining (ACP).

Core innovation: inject evasion robustness into the representation space.

Objectives:
- ACP Loss: clean malicious and evasion malicious should be close,
  both far from benign
- Classification Loss: detection head must classify both clean and evasion samples
- MAWI background constraint (prevent forgetting)
- Evasion type discrimination (auxiliary)
- Multi-intensity training for robustness across all attack strengths
"""
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.common import load_config, set_seed, setup_logger, get_device
from data.dataset import TrafficDataset, AdversarialDataset, MAWIDataset, load_cicids_data
from model.advfusion import AdvFusion
from loss.losses import acp_loss, info_nce_loss


def train_stage2(config_path: str = 'config/stage2_adversarial.yaml'):
    """Main training loop for Stage 2."""
    config = load_config(config_path)
    set_seed(42)

    device = get_device()
    logger = setup_logger('stage2', config.get('save', {}).get('log_dir', 'save/logs/stage2'))

    logger.info("=" * 60)
    logger.info("Stage 2: Adversarial Contrastive Pretraining (ACP)")
    logger.info(f"Device: {device}")
    logger.info("=" * 60)

    # --- Load CIC-IDS2017 data (UNIFIED SPLIT) ---
    data_cfg = config['data']
    cicids_json = data_cfg['cicids_json']
    segment_len = data_cfg['segment_len']

    logger.info(f"Loading CIC-IDS2017 data from: {cicids_json}")
    logger.info(f"[IMPORTANT] Using UNIFIED split to prevent data leakage")

    from data.split_manager import get_unified_split
    train_ds, val_ds, test_ds = get_unified_split(
        cicids_json,
        segment_len=segment_len,
        train_ratio=0.6,
        val_ratio=0.2,
        balance_ratio=1.0,
        seed=42,
    )
    logger.info(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    # Create adversarial dataset (on-the-fly evasion with multi-intensity)
    evasion_cfg = config['evasion']
    intensity_levels = evasion_cfg.get('intensity_levels', [0.1, 0.3, 0.5])
    logger.info(f"Multi-intensity training: {intensity_levels}")

    adv_dataset = AdversarialDataset(
        train_ds,
        attacks=evasion_cfg['attacks'],
        intensity=evasion_cfg['default_intensity'],
        mode='random',
        intensity_levels=intensity_levels,
    )
    adv_loader = DataLoader(adv_dataset, batch_size=config['training']['batch_size'],
                            shuffle=True, num_workers=data_cfg['num_workers'])

    # Load MAWI for background constraint
    mawi_dataset = MAWIDataset(data_cfg['mawi_dir'], segment_len,
                               pre_train_ratio=0.1)
    logger.info(f"MAWI background samples: {len(mawi_dataset)}")

    # --- Load Stage 1 model ---
    model_cfg = config['model']
    model = AdvFusion(model_cfg).to(device)

    stage1_path = model_cfg['stage1_checkpoint']
    if os.path.exists(stage1_path):
        logger.info(f"Loading Stage 1 checkpoint: {stage1_path}")
        model.load_pretrained(stage1_path, strict=False)
    else:
        logger.warning(f"Stage 1 checkpoint not found: {stage1_path}, using random init")

    # --- Optimizer ---
    train_cfg = config['training']
    optimizer = AdamW(model.parameters(), lr=train_cfg['lr'],
                      weight_decay=train_cfg['weight_decay'])
    scheduler = CosineAnnealingLR(optimizer, T_max=train_cfg['epochs'])

    # --- Loss weights ---
    loss_cfg = config['loss']
    acp_w = loss_cfg['acp_weight']
    ipc_w = loss_cfg['ipc_mawi_weight']
    evd_w = loss_cfg['evasion_cls_weight']
    cls_w = loss_cfg.get('cls_weight', 0.5)  # NEW: classification loss weight
    temperature = loss_cfg['temperature']
    use_hard_neg = loss_cfg.get('hard_negative_mining', True)

    logger.info(f"Loss weights: ACP={acp_w}, IPC={ipc_w}, EVD={evd_w}, CLS={cls_w}")

    # --- Validation loader ---
    val_loader = DataLoader(val_ds, batch_size=config['training']['batch_size'],
                            shuffle=False, num_workers=data_cfg['num_workers'])

    # --- Evasion validation dataset (subset of val for speed) ---
    from data.dataset import AdversarialDataset as AdvDS
    evasion_cfg = config['evasion']
    evasion_val_dataset = AdvDS(
        val_ds,
        attacks=evasion_cfg['attacks'],
        intensity=evasion_cfg['default_intensity'],
        mode='random',
        intensity_levels=[0.3, 0.5],  # Use moderate intensities for validation
    )
    evasion_val_loader = DataLoader(evasion_val_dataset, batch_size=config['training']['batch_size'],
                                     shuffle=False, num_workers=data_cfg['num_workers'])

    # --- Training loop ---
    best_val_f1 = 0.0
    model_dir = config['save']['model_dir']
    os.makedirs(model_dir, exist_ok=True)

    for epoch in range(train_cfg['epochs']):
        model.train()
        epoch_losses = {'total': 0, 'acp': 0, 'ipc': 0, 'evd': 0, 'cls_clean': 0, 'cls_evasion': 0}
        n_batches = 0

        for batch in adv_loader:
            seq = batch['seq'].to(device)
            nonseq = batch['nonseq'].to(device)
            interact = batch['interact'].to(device)
            evasion_seq = batch['evasion_seq'].to(device)
            evasion_nonseq = batch['evasion_nonseq'].to(device)
            evasion_interact = batch['evasion_interact'].to(device)
            labels = batch['label'].to(device)
            atk_types = batch['attack_type'].to(device)

            # Separate malicious and benign
            mal_mask = labels != 0
            ben_mask = labels == 0

            if mal_mask.sum() == 0 or ben_mask.sum() == 0:
                continue

            # --- Forward: clean samples ---
            outputs_clean = model(seq, nonseq, interact)
            z_clean = outputs_clean['z_projected']  # [B, proj_dim]
            z_fused_clean = outputs_clean['z_fused']

            # --- Forward: evasion samples (malicious only) ---
            outputs_evasion = model(evasion_seq[mal_mask], evasion_nonseq[mal_mask], evasion_interact[mal_mask])
            z_evasion = outputs_evasion['z_projected']  # [B_mal, proj_dim]
            evasion_logits = outputs_evasion['evasion_logits']

            # ===== 1. ACP Loss =====
            z_c = z_clean[mal_mask]  # clean malicious
            z_e = z_evasion          # evasion malicious
            z_b = z_clean[ben_mask]  # benign

            l_acp = acp_loss(z_c, z_e, z_b, temperature=temperature,
                             hard_negative=use_hard_neg)

            # ===== 2. Classification loss on CLEAN samples (NEW) =====
            l_cls_clean = F.cross_entropy(outputs_clean['logits'], labels)

            # ===== 3. Classification loss on EVASION samples (NEW - CRITICAL) =====
            # Evasion samples are malicious, their label should be the original malicious label
            evasion_labels = labels[mal_mask]
            l_cls_evasion = F.cross_entropy(outputs_evasion['logits'], evasion_labels)

            # ===== 4. Evasion type discrimination loss =====
            valid_atk = atk_types[mal_mask]
            valid_mask = valid_atk >= 0
            if valid_mask.sum() > 0:
                l_evd = F.cross_entropy(evasion_logits[valid_mask], valid_atk[valid_mask])
            else:
                l_evd = torch.tensor(0.0, device=device)

            # ===== 5. MAWI background constraint (periodic) =====
            l_ipc = torch.tensor(0.0, device=device)
            if n_batches % 10 == 0 and len(mawi_dataset) > 0:
                mawi_batch = mawi_dataset.get_contrast_batch()
                mawi_out = model(
                    mawi_batch['seq'].to(device),
                    mawi_batch['nonseq'].to(device),
                    mawi_batch['interact'].to(device),
                )
                l_ipc = info_nce_loss(mawi_out['z_projected'], temperature=temperature)

            # ===== Total loss =====
            loss = (acp_w * l_acp
                    + cls_w * l_cls_clean
                    + cls_w * l_cls_evasion
                    + evd_w * l_evd
                    + ipc_w * l_ipc)

            # --- Backward ---
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_losses['total'] += loss.item()
            epoch_losses['acp'] += l_acp.item()
            epoch_losses['ipc'] += l_ipc.item()
            epoch_losses['evd'] += l_evd.item()
            epoch_losses['cls_clean'] += l_cls_clean.item()
            epoch_losses['cls_evasion'] += l_cls_evasion.item()
            n_batches += 1

        scheduler.step()

        if n_batches > 0:
            avg = {k: v / n_batches for k, v in epoch_losses.items()}

            # --- Validation (clean + evasion) ---
            model.eval()
            val_preds = []
            val_labels = []

            # Clean validation
            with torch.no_grad():
                for batch in val_loader:
                    v_seq = batch['seq'].to(device)
                    v_nonseq = batch['nonseq'].to(device)
                    v_interact = batch['interact'].to(device)
                    v_labels = batch['label'].to(device)

                    v_outputs = model(v_seq, v_nonseq, v_interact)
                    val_preds.extend(v_outputs['logits'].argmax(dim=-1).cpu().tolist())
                    val_labels.extend(v_labels.cpu().tolist())

            val_preds_t = torch.tensor(val_preds)
            val_labels_t = torch.tensor(val_labels)
            tp = ((val_preds_t == 1) & (val_labels_t == 1)).sum().float()
            fp = ((val_preds_t == 1) & (val_labels_t == 0)).sum().float()
            fn = ((val_preds_t == 0) & (val_labels_t == 1)).sum().float()
            clean_f1 = 2 * (tp / (tp + fp + 1e-8)) * (tp / (tp + fn + 1e-8)) / \
                       ((tp / (tp + fp + 1e-8)) + (tp / (tp + fn + 1e-8)) + 1e-8)

            # Evasion validation
            ev_preds = []
            ev_labels = []
            with torch.no_grad():
                for batch in evasion_val_loader:
                    ev_seq = batch['evasion_seq'].to(device)
                    ev_nonseq = batch['evasion_nonseq'].to(device)
                    ev_interact = batch['evasion_interact'].to(device)
                    ev_label = batch['label'].to(device)

                    ev_outputs = model(ev_seq, ev_nonseq, ev_interact)
                    ev_preds.extend(ev_outputs['logits'].argmax(dim=-1).cpu().tolist())
                    ev_labels.extend(ev_label.cpu().tolist())

            ev_preds_t = torch.tensor(ev_preds)
            ev_labels_t = torch.tensor(ev_labels)
            tp_ev = ((ev_preds_t == 1) & (ev_labels_t == 1)).sum().float()
            fp_ev = ((ev_preds_t == 1) & (ev_labels_t == 0)).sum().float()
            fn_ev = ((ev_preds_t == 0) & (ev_labels_t == 1)).sum().float()
            evasion_f1 = 2 * (tp_ev / (tp_ev + fp_ev + 1e-8)) * (tp_ev / (tp_ev + fn_ev + 1e-8)) / \
                         ((tp_ev / (tp_ev + fp_ev + 1e-8)) + (tp_ev / (tp_ev + fn_ev + 1e-8)) + 1e-8)

            combined_f1 = (clean_f1 + evasion_f1) / 2.0

            logger.info(
                f"Epoch {epoch + 1}/{train_cfg['epochs']} | "
                f"Total: {avg['total']:.4f} | ACP: {avg['acp']:.4f} | "
                f"CLS_clean: {avg['cls_clean']:.4f} | CLS_evasion: {avg['cls_evasion']:.4f} | "
                f"EVD: {avg['evd']:.4f} | IPC: {avg['ipc']:.4f} | "
                f"Clean F1: {clean_f1:.4f} | Evasion F1: {evasion_f1:.4f} | "
                f"LR: {scheduler.get_last_lr()[0]:.6f}"
            )

            # Save best by combined F1 (evasion-weighted)
            if combined_f1 > best_val_f1:
                best_val_f1 = combined_f1
                model.save(os.path.join(model_dir, 'stage2_best_f1.pt'),
                           optimizer=optimizer, epoch=epoch,
                           clean_f1=clean_f1, evasion_f1=evasion_f1, combined_f1=combined_f1)
                logger.info(f"  -> New best model (Clean F1={clean_f1:.4f}, Evasion F1={evasion_f1:.4f})")

    model.save(os.path.join(model_dir, 'stage2_final.pt'), optimizer=optimizer,
               epoch=train_cfg['epochs'])
    logger.info(f"Stage 2 complete. Best combined F1: {best_val_f1:.4f}")

    # Compute Fisher matrix for EWC
    logger.info("Computing Fisher Information Matrix for EWC...")
    from loss.losses import EWC
    ewc = EWC(model, device)
    fisher_loader = DataLoader(adv_dataset, batch_size=config['training']['batch_size'],
                               shuffle=True)
    ewc.compute_fisher(fisher_loader, n_samples=config.get('ewc', {}).get('fisher_samples', 500))
    torch.save({
        'fisher': {k: v.cpu() for k, v in ewc.fisher.items()},
        'optimal_params': {k: v.cpu() for k, v in ewc.optimal_params.items()},
    }, os.path.join(model_dir, 'ewc_stage2.pt'))
    logger.info("Fisher matrix saved.")

    return model


if __name__ == '__main__':
    train_stage2()

"""
Stage 3: Joint Calibration.

Prevents:
1. Catastrophic forgetting (via EWC)
2. Overfitting to evasion patterns (via mixed sampling)

Data: MAWI background + clean labeled + evasion labeled
Classification on both clean AND evasion samples for robust detection.
"""
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.common import load_config, set_seed, setup_logger, get_device
from data.dataset import TrafficDataset, MAWIDataset, CalibrationDataset, load_cicids_data
from model.advfusion import AdvFusion
from loss.losses import acp_loss, EWC


def train_stage3(config_path: str = 'config/stage3_calibration.yaml'):
    """Main training loop for Stage 3."""
    config = load_config(config_path)
    set_seed(42)

    device = get_device()
    logger = setup_logger('stage3', config.get('save', {}).get('log_dir', 'save/logs/stage3'))

    logger.info("=" * 60)
    logger.info("Stage 3: Joint Calibration")
    logger.info(f"Device: {device}")
    logger.info("=" * 60)

    # --- Data (UNIFIED SPLIT) ---
    data_cfg = config['data']
    cicids_json = data_cfg['cicids_json']
    segment_len = data_cfg['segment_len']

    logger.info(f"Loading data...")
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
    mawi_dataset = MAWIDataset(data_cfg['mawi_dir'], segment_len, pre_train_ratio=0.1)

    # Multi-intensity training
    evasion_cfg = config['evasion']
    intensity_levels = evasion_cfg.get('intensity_levels', [0.1, 0.3, 0.5])
    logger.info(f"Multi-intensity calibration: {intensity_levels}")

    cal_dataset = CalibrationDataset(
        train_ds, mawi_dataset,
        evasion_ratio=data_cfg['evasion_ratio'],
        mawi_ratio=data_cfg['mawi_ratio'],
        intensity=evasion_cfg['default_intensity'],
        intensity_levels=intensity_levels,
    )
    cal_loader = DataLoader(cal_dataset, batch_size=config['training']['batch_size'],
                            shuffle=True, num_workers=data_cfg['num_workers'])

    val_loader = DataLoader(val_ds, batch_size=config['training']['batch_size'],
                            shuffle=False, num_workers=data_cfg['num_workers'])

    # --- Evasion validation dataset ---
    from data.dataset import AdversarialDataset as AdvDS
    evasion_val_dataset = AdvDS(
        val_ds,
        attacks=evasion_cfg['attacks'],
        intensity=evasion_cfg['default_intensity'],
        mode='random',
        intensity_levels=[0.3, 0.5],
    )
    evasion_val_loader = DataLoader(evasion_val_dataset, batch_size=config['training']['batch_size'],
                                     shuffle=False, num_workers=data_cfg['num_workers'])

    logger.info(f"Calibration samples: {len(cal_dataset)}")
    logger.info(f"Val samples: {len(val_ds)}")

    # --- Load Stage 2 model ---
    model_cfg = config['model']
    model = AdvFusion(model_cfg).to(device)

    stage2_path = model_cfg['stage2_checkpoint']
    if os.path.exists(stage2_path):
        logger.info(f"Loading Stage 2 checkpoint: {stage2_path}")
        model.load_pretrained(stage2_path, strict=False)
    else:
        logger.warning(f"Stage 2 checkpoint not found, using random init")

    # --- Load EWC ---
    ewc_cfg = config.get('ewc', {})
    ewc_path = os.path.join(os.path.dirname(stage2_path), 'ewc_stage2.pt')
    ewc_regularizer = None

    if os.path.exists(ewc_path):
        logger.info(f"Loading EWC Fisher matrix: {ewc_path}")
        ewc_data = torch.load(ewc_path, map_location=device)
        ewc_regularizer = EWC(model, device)
        ewc_regularizer.fisher = {k: v.to(device) for k, v in ewc_data['fisher'].items()}
        ewc_regularizer.optimal_params = {k: v.to(device) for k, v in ewc_data['optimal_params'].items()}
    else:
        logger.warning("EWC Fisher matrix not found, skipping EWC regularization")

    # --- Optimizer ---
    train_cfg = config['training']
    optimizer = SGD(model.parameters(), lr=train_cfg['lr'],
                    weight_decay=train_cfg['weight_decay'], momentum=0.9)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    # --- Loss weights ---
    loss_cfg = config['loss']
    cls_w = loss_cfg['cls_weight']
    ewc_w = loss_cfg['ewc_weight']
    acp_w = loss_cfg['acp_weight']
    evasion_cls_w = loss_cfg.get('evasion_cls_weight', 0.5)  # NEW: evasion classification weight

    logger.info(f"Loss weights: CLS={cls_w}, EWC={ewc_w}, ACP={acp_w}, EVASION_CLS={evasion_cls_w}")

    # --- Training loop ---
    best_val_loss = float('inf')
    best_val_f1 = 0.0
    model_dir = config['save']['model_dir']
    os.makedirs(model_dir, exist_ok=True)

    for epoch in range(train_cfg['epochs']):
        # --- Train ---
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        n_batches = 0
        epoch_losses = {'cls': 0, 'ewc': 0, 'acp': 0, 'evasion_cls': 0}

        for batch in cal_loader:
            seq = batch['seq'].to(device)
            nonseq = batch['nonseq'].to(device)
            interact = batch['interact'].to(device)
            labels = batch['label'].to(device)
            evasion_seq = batch['evasion_seq'].to(device)
            evasion_nonseq = batch['evasion_nonseq'].to(device)
            evasion_interact = batch['evasion_interact'].to(device)
            is_evasion = batch['is_evasion'].to(device)

            outputs = model(seq, nonseq, interact)
            logits = outputs['logits']

            # 1. Classification loss on clean/original samples
            l_cls = F.cross_entropy(logits, labels)

            # 2. EWC penalty
            l_ewc = ewc_regularizer.penalty() if ewc_regularizer else torch.tensor(0.0)

            # 3. Classification loss on evasion samples (CRITICAL FIX)
            mal_mask = labels != 0
            ben_mask = labels == 0
            ev_mask = is_evasion == 1
            l_evasion_cls = torch.tensor(0.0, device=device)
            l_acp = torch.tensor(0.0, device=device)

            mal_ev_mask = mal_mask & ev_mask
            if mal_ev_mask.sum() > 0:
                # Get indices of malicious evasion samples
                mal_ev_indices = torch.where(mal_ev_mask)[0]

                # Forward pass on evasion features
                ev_outputs = model(
                    evasion_seq[mal_ev_indices],
                    evasion_nonseq[mal_ev_indices],
                    evasion_interact[mal_ev_indices]
                )

                # 3a. Classification loss: evasion samples should be classified as malicious
                ev_labels = labels[mal_ev_indices]  # original malicious labels
                l_evasion_cls = F.cross_entropy(ev_outputs['logits'], ev_labels)

                # 3b. ACP preservation: clean malicious vs evasion malicious representations
                n_ev = len(mal_ev_indices)
                z_c_ev = outputs['z_projected'][mal_ev_indices]  # clean malicious projected

                if ben_mask.sum() > 0:
                    ben_indices = torch.where(ben_mask)[0]
                    n_ben = min(len(ben_indices), n_ev * 2)
                    z_b = outputs['z_projected'][ben_indices[:n_ben]]

                    l_acp = acp_loss(
                        z_c_ev,
                        ev_outputs['z_projected'],
                        z_b,
                        temperature=loss_cfg.get('temperature', 0.07)
                    )

            loss = (cls_w * l_cls
                    + ewc_w * l_ewc
                    + acp_w * l_acp
                    + evasion_cls_w * l_evasion_cls)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()
            preds = logits.argmax(dim=-1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.shape[0]
            n_batches += 1

            epoch_losses['cls'] += l_cls.item()
            epoch_losses['ewc'] += l_ewc.item() if isinstance(l_ewc, torch.Tensor) else l_ewc
            epoch_losses['acp'] += l_acp.item()
            epoch_losses['evasion_cls'] += l_evasion_cls.item()

        train_acc = train_correct / max(train_total, 1)
        avg_train_loss = train_loss / max(n_batches, 1)
        avg_losses = {k: v / max(n_batches, 1) for k, v in epoch_losses.items()}

        # --- Validate (clean + evasion) ---
        model.eval()

        # Clean validation
        val_loss = 0
        val_preds = []
        val_labels = []
        with torch.no_grad():
            for batch in val_loader:
                seq = batch['seq'].to(device)
                nonseq = batch['nonseq'].to(device)
                interact = batch['interact'].to(device)
                labels = batch['label'].to(device)

                outputs = model(seq, nonseq, interact)
                val_loss += F.cross_entropy(outputs['logits'], labels).item()
                val_preds.extend(outputs['logits'].argmax(dim=-1).cpu().tolist())
                val_labels.extend(labels.cpu().tolist())

        avg_val_loss = val_loss / max(len(val_loader), 1)
        scheduler.step(avg_val_loss)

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
            f"Train Loss: {avg_train_loss:.4f} (CLS={avg_losses['cls']:.4f} "
            f"EWC={avg_losses['ewc']:.4f} ACP={avg_losses['acp']:.4f} "
            f"EV_CLS={avg_losses['evasion_cls']:.4f}), Acc: {train_acc:.4f} | "
            f"Clean F1: {clean_f1:.4f} | Evasion F1: {evasion_f1:.4f}"
        )

        # Select best model by combined F1
        if combined_f1 > best_val_f1:
            best_val_f1 = combined_f1
            model.save(os.path.join(model_dir, 'stage3_best.pt'),
                       optimizer=optimizer, epoch=epoch,
                       clean_f1=clean_f1, evasion_f1=evasion_f1, combined_f1=combined_f1)
            logger.info(f"  -> New best model (Clean F1={clean_f1:.4f}, Evasion F1={evasion_f1:.4f})")

    model.save(os.path.join(model_dir, 'stage3_final.pt'), optimizer=optimizer,
               epoch=train_cfg['epochs'])
    logger.info(f"Stage 3 complete. Best val F1: {best_val_f1:.4f}")
    logger.info(f"Final model: {os.path.join(model_dir, 'stage3_best.pt')}")

    return model


if __name__ == '__main__':
    train_stage3()

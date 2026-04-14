"""
Evaluation module for AdvFusion.

Evaluates model on:
1. Clean traffic detection (F1, Precision, Recall)
2. 5 evasion attacks x 3 intensity levels (robustness)
3. Comparison with baselines

Metrics aligned with Wedjat: F1, Precision, Recall.
"""
import os
import sys
import json
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.common import load_config, set_seed, setup_logger, get_device
from data.dataset import TrafficDataset, load_cicids_data
from data.evasion_generator import apply_attack_full, ATTACK_TYPES
from model.advfusion import AdvFusion


def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """Compute Precision, Recall, F1 (aligned with Wedjat).

    Binary classification: 0=benign, 1=malicious.
    """
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / max(tp + fp + fn + tn, 1)

    return {
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1': round(f1, 4),
        'accuracy': round(accuracy, 4),
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
    }


@torch.no_grad()
def evaluate_clean(model: AdvFusion, dataloader: DataLoader,
                   device: torch.device) -> Dict[str, float]:
    """Evaluate on clean traffic.

    Returns metrics dict with precision, recall, f1.
    """
    model.eval()
    all_preds = []
    all_labels = []

    for batch in dataloader:
        seq = batch['seq'].to(device)
        nonseq = batch['nonseq'].to(device)
        interact = batch['interact'].to(device)
        labels = batch['label']

        outputs = model(seq, nonseq, interact)
        preds = outputs['logits'].argmax(dim=-1).cpu()

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    return compute_metrics(all_labels, all_preds)


@torch.no_grad()
def evaluate_evasion(model: AdvFusion, dataset: TrafficDataset,
                     attacks: List[str], intensities: List[float],
                     device: torch.device,
                     segment_len: int = 100) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Evaluate under evasion attacks.

    For each malicious sample in the dataset, apply each attack at each intensity,
    then measure detection performance.

    Returns:
        {attack_type: {intensity_str: {precision, recall, f1}}}
    """
    model.eval()
    results = {}

    for attack_type in attacks:
        results[attack_type] = {}
        logger = setup_logger(f'eval_{attack_type}')

        for intensity in intensities:
            all_preds = []
            all_labels = []

            # Process in batches
            batch_size = 64
            for i in range(0, len(dataset), batch_size):
                batch_samples = dataset.samples[i:i + batch_size]
                seqs, nonseqs, interacts, labels = [], [], [], []

                for s in batch_samples:
                    label = s['label']

                    if label != 0:
                        # Malicious: apply evasion attack
                        attacked = apply_attack_full(s, attack_type, intensity, segment_len)
                        seq_feat = attacked['seq_feature']
                        nonseq_feat = attacked['nonseq_feature']
                        interact_feat = attacked['interact_feature']
                    else:
                        # Benign: no attack
                        seq_feat, _ = s['seq_feature'][:segment_len], s.get('len', len(s['seq_feature']))
                        if len(seq_feat) < segment_len:
                            seq_feat = seq_feat + [[0, 0]] * (segment_len - len(seq_feat))
                        else:
                            seq_feat = seq_feat[:segment_len]
                        nonseq_feat = s['nonseq_feature']
                        interact_feat = s['interact_feature']

                    seqs.append(seq_feat)
                    nonseqs.append(nonseq_feat)
                    interacts.append(interact_feat)
                    labels.append(label)

                seq_t = torch.tensor(seqs, dtype=torch.long).to(device)
                nonseq_t = torch.tensor(nonseqs, dtype=torch.float32).to(device)
                interact_t = torch.tensor(interacts, dtype=torch.float32).to(device)

                outputs = model(seq_t, nonseq_t, interact_t)
                preds = outputs['logits'].argmax(dim=-1).cpu().tolist()

                all_preds.extend(preds)
                all_labels.extend(labels)

            metrics = compute_metrics(all_labels, all_preds)
            results[attack_type][f'intensity_{intensity}'] = metrics

    return results


def run_evaluation(config_path: str = 'config/eval.yaml') -> Dict:
    """Run full evaluation pipeline."""
    config = load_config(config_path)
    set_seed(42)

    device = get_device()
    logger = setup_logger('evaluation', config.get('output', {}).get('results_dir', 'save/results'))

    logger.info("=" * 60)
    logger.info("AdvFusion Evaluation")
    logger.info(f"Device: {device}")
    logger.info("=" * 60)

    # --- Load model ---
    model_cfg = config['model']
    model = AdvFusion(model_cfg).to(device)

    ckpt_path = model_cfg['checkpoint']
    if os.path.exists(ckpt_path):
        logger.info(f"Loading model: {ckpt_path}")
        model.load_pretrained(ckpt_path, strict=False)
    else:
        logger.error(f"Model checkpoint not found: {ckpt_path}")
        return {}

    model.eval()

    # --- Load test data (UNIFIED SPLIT) ---
    data_cfg = config['data']

    # Always use the same unified split as training
    from data.split_manager import get_unified_split
    _, _, test_ds = get_unified_split(
        data_cfg['cicids_json'],
        segment_len=data_cfg['segment_len'],
        train_ratio=0.6,
        val_ratio=0.2,
        balance_ratio=1.0,
        seed=42,
    )

    test_loader = DataLoader(test_ds, batch_size=data_cfg['batch_size'],
                             shuffle=False, num_workers=data_cfg['num_workers'])
    logger.info(f"Test samples: {len(test_ds)}")

    results = {}

    # --- Scenario A: Clean detection ---
    logger.info("\n--- Scenario A: Clean Traffic Detection ---")
    clean_metrics = evaluate_clean(model, test_loader, device)
    results['clean'] = clean_metrics
    logger.info(f"  Precision: {clean_metrics['precision']:.4f}")
    logger.info(f"  Recall:    {clean_metrics['recall']:.4f}")
    logger.info(f"  F1:        {clean_metrics['f1']:.4f}")

    # --- Scenario B: Evasion robustness ---
    logger.info("\n--- Scenario B: Evasion Attack Robustness ---")
    evasion_cfg = config['evasion']
    evasion_results = evaluate_evasion(
        model, test_ds,
        attacks=evasion_cfg['attacks'],
        intensities=evasion_cfg['intensity_levels'],
        device=device,
        segment_len=data_cfg['segment_len'],
    )
    results['evasion'] = evasion_results

    for atk_type, intensities in evasion_results.items():
        for int_key, metrics in intensities.items():
            logger.info(f"  {atk_type} @ {int_key}: "
                        f"F1={metrics['f1']:.4f}, P={metrics['precision']:.4f}, R={metrics['recall']:.4f}")

    # --- Save results ---
    output_dir = config.get('output', {}).get('results_dir', 'save/results')
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, 'evaluation_results.json')

    # Convert non-serializable types
    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, (int, float, str)):
            return obj
        return str(obj)

    with open(results_path, 'w') as f:
        json.dump(make_serializable(results), f, indent=2)
    logger.info(f"\nResults saved to: {results_path}")

    # --- Print summary table ---
    logger.info("\n" + "=" * 80)
    logger.info("RESULTS SUMMARY")
    logger.info("=" * 80)
    logger.info(f"{'Scenario':<30} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    logger.info("-" * 80)
    logger.info(f"{'Clean':<30} {clean_metrics['precision']:>10.4f} "
                f"{clean_metrics['recall']:>10.4f} {clean_metrics['f1']:>10.4f}")

    for atk_type in evasion_cfg['attacks']:
        for int_level in evasion_cfg['intensity_levels']:
            key = f'intensity_{int_level}'
            if atk_type in evasion_results and key in evasion_results[atk_type]:
                m = evasion_results[atk_type][key]
                label = f"{atk_type} (ε={int_level})"
                logger.info(f"{label:<30} {m['precision']:>10.4f} "
                            f"{m['recall']:>10.4f} {m['f1']:>10.4f}")
    logger.info("=" * 80)

    return results


if __name__ == '__main__':
    run_evaluation()

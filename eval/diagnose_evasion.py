"""
Evasion attack diagnostic tool.

Verifies that evasion attacks actually change model predictions.
"""
import sys
import os
import torch
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.common import load_config, get_device
from data.dataset import load_cicids_data
from data.evasion_generator import apply_attack_full, ATTACK_TYPES
from data.balanced_eval import load_balanced_data
from model.advfusion import AdvFusion


@torch.no_grad()
def diagnose_evasion(
    model_path: str = 'save/stage3/stage3_best.pt',
    config_path: str = 'config/eval.yaml',
    use_balanced_test: bool = True,
    n_samples: int = 100
):
    """Diagnose whether evasion attacks actually change model predictions.

    For each malicious sample, compare:
    1. Prediction on clean sample
    2. Prediction on evasion sample
    3. Feature differences

    Args:
        model_path: path to trained model checkpoint
        config_path: path to eval config
        use_balanced_test: use balanced test set (recommended)
        n_samples: number of malicious samples to test
    """
    device = get_device()
    config = load_config(config_path)

    # Load model
    model = AdvFusion(config['model']).to(device)
    model.load_pretrained(model_path, strict=False)
    model.eval()

    # Load test data
    data_cfg = config['data']
    if use_balanced_test:
        _, _, test_ds = load_balanced_data(
            data_cfg['cicids_json'],
            segment_len=data_cfg['segment_len'],
            test_balance_ratio=1.0,
            seed=42
        )
    else:
        _, _, test_ds = load_cicids_data(
            data_cfg['cicids_json'],
            data_cfg['segment_len']
        )

    # Get malicious samples
    mal_samples = [s for s in test_ds.samples if s['label'] == 1][:n_samples]

    print(f"\n{'='*70}")
    print(f"EVASION ATTACK DIAGNOSTIC")
    print(f"{'='*70}")
    print(f"Model: {model_path}")
    print(f"Test set: {'Balanced (1:1)' if use_balanced_test else 'Original (unbalanced)'}")
    print(f"Malicious samples tested: {len(mal_samples)}")
    print(f"{'='*70}\n")

    # Test each attack type
    results = defaultdict(lambda: {
        'clean_correct': 0,
        'evasion_correct': 0,
        'prediction_changed': 0,
        'evasion_successful': 0,  # clean correct -> evasion wrong
        'feature_drift': [],
        'confidence_drop': []
    })

    for attack_type in ATTACK_TYPES:
        print(f"\n[Testing] {attack_type}...")

        for sample in mal_samples:
            # Clean prediction
            seq_t = torch.tensor([sample['seq_feature'][:100]], dtype=torch.long).to(device)
            nonseq_t = torch.tensor([sample['nonseq_feature']], dtype=torch.float32).to(device)
            interact_t = torch.tensor([sample['interact_feature']], dtype=torch.float32).to(device)

            with torch.no_grad():
                clean_out = model(seq_t, nonseq_t, interact_t)
                clean_pred = clean_out['logits'].argmax(dim=-1).item()
                clean_prob = torch.softmax(clean_out['logits'], dim=-1)[0, 1].item()

            # Apply evasion
            attacked = apply_attack_full(sample, attack_type, intensity=0.3, max_len=100)
            seq_attacked = torch.tensor([attacked['seq_feature']], dtype=torch.long).to(device)
            nonseq_attacked = torch.tensor([attacked['nonseq_feature']], dtype=torch.float32).to(device)
            interact_attacked = torch.tensor([attacked['interact_feature']], dtype=torch.float32).to(device)

            with torch.no_grad():
                evasion_out = model(seq_attacked, nonseq_attacked, interact_attacked)
                evasion_pred = evasion_out['logits'].argmax(dim=-1).item()
                evasion_prob = torch.softmax(evasion_out['logits'], dim=-1)[0, 1].item()

            # Record results
            res = results[attack_type]
            if clean_pred == 1:
                res['clean_correct'] += 1
            if evasion_pred == 1:
                res['evasion_correct'] += 1
            if clean_pred != evasion_pred:
                res['prediction_changed'] += 1
            if clean_pred == 1 and evasion_pred == 0:
                res['evasion_successful'] += 1

            # Feature drift (Euclidean distance)
            clean_feat = np.concatenate([
                sample['nonseq_feature'],
                sample['interact_feature']
            ])
            evasion_feat = np.concatenate([
                attacked['nonseq_feature'],
                attacked['interact_feature']
            ])
            drift = np.linalg.norm(clean_feat - evasion_feat)
            res['feature_drift'].append(drift)

            # Confidence drop
            if clean_pred == 1:
                res['confidence_drop'].append(clean_prob - evasion_prob)

    # Print summary
    print(f"\n{'='*70}")
    print(f"DIAGNOSTIC RESULTS SUMMARY")
    print(f"{'='*70}\n")

    print(f"{'Attack Type':<20} {'Clean':<8} {'Evasion':<8} {'Changed':<8} "
          f"{'Successful':<12} {'Avg Feature Drift':<18}")
    print("-" * 100)

    for attack_type in ATTACK_TYPES:
        res = results[attack_type]
        n = len(mal_samples)
        clean_acc = res['clean_correct'] / n * 100
        evasion_acc = res['evasion_correct'] / n * 100
        changed_rate = res['prediction_changed'] / n * 100
        success_rate = res['evasion_successful'] / n * 100
        avg_drift = np.mean(res['feature_drift'])

        print(f"{attack_type:<20} {clean_acc:>6.1f}%  {evasion_acc:>6.1f}%  "
              f"{changed_rate:>6.1f}%  {success_rate:>10.1f}%  {avg_drift:>14.4f}")

    print(f"\n{'='*70}")
    print("INTERPRETATION:")
    print("=" * 70)
    print("- Clean: Model correctly identifies as malicious (clean sample)")
    print("- Evasion: Model correctly identifies as malicious (after attack)")
    print("- Changed: Prediction changed after attack")
    print("- Successful: Attack succeeded (clean correct -> evasion wrong)")
    print("- Feature Drift: Average L2 distance between clean/evasion features")
    print()
    print("IDEAL RESULTS (for a robust model):")
    print("  - Evasion rate should be close to Clean rate (attack doesn't work)")
    print("  - Successful rate should be LOW (< 10%)")
    print("  - Changed rate should be LOW (< 20%)")
    print()
    print("PROBLEMATIC RESULTS (attack too effective):")
    print("  - Evasion rate << Clean rate")
    print("  - Successful rate HIGH (> 50%)")
    print("  - Changed rate HIGH (> 70%)")
    print("=" * 70)

    # Check for problems
    print("\nDIAGNOSTIC ALERTS:")
    for attack_type in ATTACK_TYPES:
        res = results[attack_type]
        n = len(mal_samples)
        success_rate = res['evasion_successful'] / n * 100

        if success_rate > 50:
            print(f"  ⚠️ {attack_type}: Attack very effective ({success_rate:.1f}% successful)")
        elif success_rate > 20:
            print(f"  ⚠ {attack_type}: Attack moderately effective ({success_rate:.1f}% successful)")
        else:
            print(f"  ✓ {attack_type}: Attack mostly ineffective ({success_rate:.1f}% successful)")

    return results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Diagnose evasion attack effectiveness')
    parser.add_argument('--model', type=str, default='save/stage3/stage3_best.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='config/eval.yaml',
                        help='Path to eval config')
    parser.add_argument('--unbalanced', action='store_true',
                        help='Use unbalanced test set (not recommended)')
    parser.add_argument('--n-samples', type=int, default=100,
                        help='Number of malicious samples to test')

    args = parser.parse_args()

    diagnose_evasion(
        model_path=args.model,
        config_path=args.config,
        use_balanced_test=not args.unbalanced,
        n_samples=args.n_samples
    )

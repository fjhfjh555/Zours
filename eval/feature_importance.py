"""
Feature importance analysis for evasion attacks.

Investigates which features are most affected by attacks
and which features the model relies on for prediction.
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
from model.advfusion import AdvFusion


@torch.no_grad()
def analyze_feature_importance(
    model_path: str = 'save/stage3/stage3_best.pt',
    config_path: str = 'config/eval.yaml',
    n_samples: int = 50
):
    """Analyze which features are most important for model predictions.

    For each feature type (seq, nonseq, interact):
    1. Measure how much it changes under attack
    2. Measure how much prediction changes when it's perturbed
    """
    device = get_device()
    config = load_config(config_path)

    # Load model
    model = AdvFusion(config['model']).to(device)
    model.load_pretrained(model_path, strict=False)
    model.eval()

    # Load test data
    data_cfg = config['data']
    _, _, test_ds = load_cicids_data(
        data_cfg['cicids_json'],
        data_cfg['segment_len']
    )

    # Get malicious samples
    mal_samples = [s for s in test_ds.samples if s['label'] == 1][:n_samples]

    print(f"\n{'='*70}")
    print(f"FEATURE IMPORTANCE ANALYSIS")
    print(f"{'='*70}")
    print(f"Samples: {len(mal_samples)}\n")

    # Analyze each attack
    for attack_type in ['random_padding', 'random_delaying']:  # Most interesting
        print(f"\n{'='*70}")
        print(f"Attack: {attack_type}")
        print(f"{'='*70}\n")

        feature_changes = {
            'nonseq': [],
            'interact': []
        }

        for sample in mal_samples:
            # Clean
            clean_nonseq = np.array(sample['nonseq_feature'])
            clean_interact = np.array(sample['interact_feature'])

            # Attacked
            attacked = apply_attack_full(sample, attack_type, intensity=0.5, max_len=100)
            att_nonseq = np.array(attacked['nonseq_feature'])
            att_interact = np.array(attacked['interact_feature'])

            # Relative changes
            nonseq_change = np.abs(clean_nonseq - att_nonseq) / (np.abs(clean_nonseq) + 1e-8)
            interact_change = np.abs(clean_interact - att_interact) / (np.abs(clean_interact) + 1e-8)

            feature_changes['nonseq'].append(nonseq_change)
            feature_changes['interact'].append(interact_change)

        # Average changes
        avg_nonseq_change = np.mean(feature_changes['nonseq'], axis=0)
        avg_interact_change = np.mean(feature_changes['interact'], axis=0)

        # Feature names
        nonseq_names = [
            'avg_pkt_len', 'std_pkt_len', 'avg_ipt', 'flow_duration',
            'first10_bytes', 'dir_changes'
        ]
        interact_names = [
            'src_pkt_count', 'dst_pkt_count', 'src_avg_len', 'dst_avg_len',
            'bidir_pkt_ratio', 'bidir_byte_ratio',
            'src_total_bytes', 'dst_total_bytes', 'src_avg_ipt', 'dst_avg_ipt',
            'flow_duration', 'unique_ports'
        ]

        print("Non-seq feature changes (sorted by impact):")
        print("-" * 70)
        for change, name in sorted(zip(avg_nonseq_change, nonseq_names), reverse=True):
            print(f"  {name:<20}: {change:>6.2%}")

        print("\nInteract feature changes (sorted by impact):")
        print("-" * 70)
        for change, name in sorted(zip(avg_interact_change, interact_names), reverse=True):
            print(f"  {name:<20}: {change:>6.2%}")

        # Most affected features
        top_nonseq = sorted(zip(avg_nonseq_change, nonseq_names), reverse=True)[:3]
        top_interact = sorted(zip(avg_interact_change, interact_names), reverse=True)[:3]

        print(f"\nTop 3 most affected non-seq features:")
        for change, name in top_nonseq:
            print(f"  - {name}: {change:.2%}")

        print(f"\nTop 3 most affected interact features:")
        for change, name in top_interact:
            print(f"  - {name}: {change:.2%}")


if __name__ == '__main__':
    analyze_feature_importance()

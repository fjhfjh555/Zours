"""
Analyze sequence feature changes under evasion attacks.
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import load_cicids_data
from data.evasion_generator import apply_attack


def analyze_seq_feature_changes(n_samples=20):
    """Analyze how sequence features change under attacks."""

    _, _, test_ds = load_cicids_data(
        'save/processed/cicids2017_tuesday.json',
        segment_len=100
    )

    mal_samples = [s for s in test_ds.samples if s['label'] == 1][:n_samples]

    print(f"\n{'='*70}")
    print(f"SEQUENCE FEATURE ANALYSIS")
    print(f"{'='*70}")
    print(f"Samples: {len(mal_samples)}\n")

    for attack_type in ['random_delaying', 'random_padding']:
        print(f"\n{'='*70}")
        print(f"Attack: {attack_type}")
        print(f"{'='*70}\n")

        total_packets = 0
        changed_packets = 0

        info_code_changes = 0
        time_pos_changes = 0

        for sample in mal_samples:
            seq = sample['seq_feature']
            attacked_seq = apply_attack(seq, attack_type, intensity=0.5)

            total_packets += len(seq)

            for i, (orig, att) in enumerate(zip(seq, attacked_seq)):
                if orig != att:
                    changed_packets += 1
                    if orig[0] != att[0]:
                        info_code_changes += 1
                    if orig[1] != att[1]:
                        time_pos_changes += 1

        print(f"Total packets: {total_packets}")
        print(f"Changed packets: {changed_packets} ({changed_packets/total_packets*100:.1f}%)")
        print(f"  - info_code changed: {info_code_changes} ({info_code_changes/total_packets*100:.1f}%)")
        print(f"  - time_pos changed: {time_pos_changes} ({time_pos_changes/total_packets*100:.1f}%)")

        # Show example
        sample = mal_samples[0]
        seq = sample['seq_feature'][:10]
        attacked_seq = apply_attack(sample['seq_feature'], attack_type, intensity=0.5)[:10]

        print(f"\nExample (first 10 packets):")
        print(f"{'Idx':<5} {'Original info_code':<20} {'Attacked info_code':<20} {'Change?'}")
        print("-" * 70)
        for i in range(10):
            orig_info = seq[i][0] if i < len(seq) else 0
            att_info = attacked_seq[i][0] if i < len(attacked_seq) else 0
            orig_time = seq[i][1] if i < len(seq) else 0
            att_time = attacked_seq[i][1] if i < len(attacked_seq) else 0

            info_change = "Y" if orig_info != att_info else "-"
            time_change = "Y" if orig_time != att_time else "-"

            print(f"{i:<5} {f'({orig_info}, {orig_time})':<20} {f'({att_info}, {att_time})':<20} "
                  f"info:{info_change} time:{time_change}")


if __name__ == '__main__':
    analyze_seq_feature_changes()

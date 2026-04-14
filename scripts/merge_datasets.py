"""
Merge Tuesday and Friday datasets for enhanced training.

Creates a combined dataset with more diverse attack types:
- Tuesday: FTP-Patator, SSH-Patator (brute force)
- Friday: Botnet, DDoS, PortScan (more sophisticated attacks)
"""
import json
import os
from collections import defaultdict


def merge_datasets():
    """Merge Tuesday and Friday datasets."""

    print("\n" + "="*70)
    print("MERGING TUESDAY + FRIDAY DATASETS")
    print("="*70)

    input_dir = "save/processed"
    output_path = os.path.join(input_dir, "cicids2017_tuesday_friday_merged.json")

    # Check if Friday processing is complete
    friday_path = os.path.join(input_dir, "cicids2017_friday_merged.json")
    if not os.path.exists(friday_path):
        print(f"[ERROR] Friday dataset not found: {friday_path}")
        print(f"[INFO] Please wait for Friday processing to complete")
        return None

    # Load datasets
    print(f"\n[INFO] Loading Tuesday dataset...")
    with open(os.path.join(input_dir, "cicids2017_tuesday.json"), 'r') as f:
        tuesday_data = json.load(f)

    print(f"[INFO] Loading Friday dataset...")
    with open(friday_path, 'r') as f:
        friday_data = json.load(f)

    # Merge
    print(f"\n[INFO] Merging datasets...")

    merged_data = {
        'benign': tuesday_data.get('benign', []) + friday_data.get('benign', []),
        'attack': tuesday_data.get('attack', []) + friday_data.get('attack', [])
    }

    # Analyze attack types (if available)
    attack_stats = defaultdict(int)
    for sample in merged_data['attack']:
        # If samples have attack type info
        if 'attack_type' in sample:
            attack_stats[sample['attack_type']] += 1
        elif 'label' in sample and sample['label'] == 1:
            attack_stats['unknown'] += 1

    # Print summary
    benign_count = len(merged_data['benign'])
    attack_count = len(merged_data['attack'])
    total = benign_count + attack_count

    print(f"\n[SUMMARY] Merged Dataset:")
    print(f"  Tuesday Benign: {len(tuesday_data.get('benign', []))}")
    print(f"  Tuesday Attack: {len(tuesday_data.get('attack', []))}")
    print(f"  Friday Benign: {len(friday_data.get('benign', []))}")
    print(f"  Friday Attack: {len(friday_data.get('attack', []))}")
    print(f"  ---")
    print(f"  Total Benign: {benign_count}")
    print(f"  Total Attack: {attack_count}")
    print(f"  Total Samples: {total}")
    print(f"  Ratio: {benign_count/max(attack_count,1):.2f}:1")

    if attack_stats:
        print(f"\n  Attack Types:")
        for atk_type, count in sorted(attack_stats.items(), key=lambda x: -x[1]):
            print(f"    {atk_type}: {count}")

    # Save merged dataset
    print(f"\n[INFO] Saving merged dataset to {output_path}...")
    with open(output_path, 'w') as f:
        json.dump(merged_data, f)

    file_size_mb = os.path.getsize(output_path) / 1024**2
    print(f"[INFO] Saved ({file_size_mb:.1f} MB)")

    return merged_data


if __name__ == '__main__':
    merge_datasets()

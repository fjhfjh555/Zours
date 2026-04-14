"""
Check for data leakage between train/val/test splits.

Detects duplicate samples that could cause inflated metrics.
"""
import sys
import os
import json
from typing import Set, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import load_cicids_data


def sample_to_key(sample: Dict) -> Tuple:
    """Convert a sample to a hashable key for comparison.

    Uses multiple features to identify duplicates:
    - seq_feature (the main feature)
    - nonseq_feature
    - interact_feature
    - id (IP addresses)
    """
    seq_key = tuple(tuple(pkt) for pkt in sample['seq_feature'])
    nonseq_key = tuple(sample['nonseq_feature'])
    interact_key = tuple(sample['interact_feature'])
    id_key = tuple(sample.get('id', [0, 0]))

    return (seq_key, nonseq_key, interact_key, id_key)


def check_exact_duplicates(train_samples, val_samples, test_samples):
    """Check for exact duplicates (all features identical)."""

    print("\n" + "="*70)
    print("EXACT DUPLICATE CHECK (all features identical)")
    print("="*70)

    # Create sets of keys
    train_keys = set(sample_to_key(s) for s in train_samples)
    val_keys = set(sample_to_key(s) for s in val_samples)
    test_keys = set(sample_to_key(s) for s in test_samples)

    # Check overlaps
    train_val_overlap = train_keys & val_keys
    train_test_overlap = train_keys & test_keys
    val_test_overlap = val_keys & test_keys

    print(f"\nTrain samples: {len(train_samples)}")
    print(f"Val samples: {len(val_samples)}")
    print(f"Test samples: {len(test_samples)}")

    print(f"\nTrain-Val exact duplicates: {len(train_val_overlap)}")
    print(f"Train-Test exact duplicates: {len(train_test_overlap)}")
    print(f"Val-Test exact duplicates: {len(val_test_overlap)}")

    if train_val_overlap or train_test_overlap or val_test_overlap:
        print("\n[WARNING] Found exact duplicates between splits!")
        return True
    else:
        print("\n[OK] No exact duplicates found")
        return False


def check_feature_based_duplicates(train_samples, val_samples, test_samples):
    """Check for duplicates based on core features (seq + nonseq + interact)."""

    print("\n" + "="*70)
    print("FEATURE-BASED DUPLICATE CHECK (seq + nonseq + interact)")
    print("="*70)

    def feature_key(sample):
        seq_key = tuple(tuple(pkt) for pkt in sample['seq_feature'])
        nonseq_key = tuple(sample['nonseq_feature'])
        interact_key = tuple(sample['interact_feature'])
        return (seq_key, nonseq_key, interact_key)

    train_keys = set(feature_key(s) for s in train_samples)
    val_keys = set(feature_key(s) for s in val_samples)
    test_keys = set(feature_key(s) for s in test_samples)

    train_val_overlap = train_keys & val_keys
    train_test_overlap = train_keys & test_keys
    val_test_overlap = val_keys & test_keys

    print(f"\nTrain-Val feature duplicates: {len(train_val_overlap)}")
    print(f"Train-Test feature duplicates: {len(train_test_overlap)}")
    print(f"Val-Test feature duplicates: {len(val_test_overlap)}")

    if train_val_overlap or train_test_overlap or val_test_overlap:
        print("\n[WARNING] Found feature duplicates between splits!")
        return True
    else:
        print("\n[OK] No feature duplicates found")
        return False


def check_ip_based_duplicates(train_samples, val_samples, test_samples):
    """Check for duplicates based on IP pairs (same flow)."""

    print("\n" + "="*70)
    print("IP-BASED DUPLICATE CHECK (same source-destination IP pair)")
    print("="*70)

    def ip_key(sample):
        return tuple(sample.get('id', [0, 0]))

    train_ips = set(ip_key(s) for s in train_samples)
    val_ips = set(ip_key(s) for s in val_samples)
    test_ips = set(ip_key(s) for s in test_samples)

    train_val_overlap = train_ips & val_ips
    train_test_overlap = train_ips & test_ips
    val_test_overlap = val_ips & test_ips

    print(f"\nUnique IP pairs in Train: {len(train_ips)}")
    print(f"Unique IP pairs in Val: {len(val_ips)}")
    print(f"Unique IP pairs in Test: {len(test_ips)}")

    print(f"\nTrain-Val IP overlap: {len(train_val_overlap)} ({len(train_val_overlap)/len(train_ips)*100:.2f}%)")
    print(f"Train-Test IP overlap: {len(train_test_overlap)} ({len(train_test_overlap)/len(train_ips)*100:.2f}%)")
    print(f"Val-Test IP overlap: {len(val_test_overlap)} ({len(val_test_overlap)/len(val_ips)*100:.2f}%)")

    if train_val_overlap or train_test_overlap or val_test_overlap:
        print("\n[WARNING] Found IP pair overlaps between splits!")
        print("   Note: This is NOT necessarily a problem if the flows are at different times")
        return True
    else:
        print("\n[OK] No IP pair overlaps found")
        return False


def check_sequence_based_duplicates(train_samples, val_samples, test_samples):
    """Check for duplicates based on sequence features only."""

    print("\n" + "="*70)
    print("SEQUENCE-BASED DUPLICATE CHECK (seq_feature only)")
    print("="*70)

    def seq_key(sample):
        return tuple(tuple(pkt) for pkt in sample['seq_feature'])

    train_seqs = set(seq_key(s) for s in train_samples)
    val_seqs = set(seq_key(s) for s in val_samples)
    test_seqs = set(seq_key(s) for s in test_samples)

    train_val_overlap = train_seqs & val_seqs
    train_test_overlap = train_seqs & test_seqs
    val_test_overlap = val_seqs & test_seqs

    print(f"\nTrain-Val sequence duplicates: {len(train_val_overlap)}")
    print(f"Train-Test sequence duplicates: {len(train_test_overlap)}")
    print(f"Val-Test sequence duplicates: {len(val_test_overlap)}")

    if train_val_overlap or train_test_overlap or val_test_overlap:
        print("\n[WARNING] Found sequence duplicates between splits!")
        return True
    else:
        print("\n[OK] No sequence duplicates found")
        return False


def check_balanced_data_leakage():
    """Check data leakage with balanced splits."""

    print("\n" + "="*70)
    print("DATA LEAKAGE DIAGNOSTIC")
    print("="*70)
    print("\nScenario 1: Original splits (unbalanced)")
    print("-" * 70)

    # Load original splits
    train_ds, val_ds, test_ds = load_cicids_data(
        'save/processed/cicids2017_tuesday.json',
        segment_len=100,
        train_ratio=0.6,
        val_ratio=0.2,
        balance_cfg=None,  # No balancing
        strategy='stratified',
        seed=42
    )

    has_leakage = False
    has_leakage |= check_exact_duplicates(train_ds.samples, val_ds.samples, test_ds.samples)
    has_leakage |= check_feature_based_duplicates(train_ds.samples, val_ds.samples, test_ds.samples)
    has_leakage |= check_sequence_based_duplicates(train_ds.samples, val_ds.samples, test_ds.samples)
    has_leakage |= check_ip_based_duplicates(train_ds.samples, val_ds.samples, test_ds.samples)

    print("\n" + "="*70)
    print("Scenario 2: Balanced splits (1:1)")
    print("-" * 70)

    # Load balanced splits
    from data.balanced_eval import load_balanced_data
    train_ds_bal, val_ds_bal, test_ds_bal = load_balanced_data(
        'save/processed/cicids2017_tuesday.json',
        segment_len=100,
        test_balance_ratio=1.0,
        seed=42
    )

    has_leakage_bal = False
    has_leakage_bal |= check_exact_duplicates(train_ds_bal.samples, val_ds_bal.samples, test_ds_bal.samples)
    has_leakage_bal |= check_feature_based_duplicates(train_ds_bal.samples, val_ds_bal.samples, test_ds_bal.samples)
    has_leakage_bal |= check_sequence_based_duplicates(train_ds_bal.samples, val_ds_bal.samples, test_ds_bal.samples)
    has_leakage_bal |= check_ip_based_duplicates(train_ds_bal.samples, val_ds_bal.samples, test_ds_bal.samples)

    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    if has_leakage:
        print("[WARNING] Original splits: DATA LEAKAGE DETECTED")
    else:
        print("[OK] Original splits: No data leakage")

    if has_leakage_bal:
        print("[WARNING] Balanced splits: DATA LEAKAGE DETECTED")
    else:
        print("[OK] Balanced splits: No data leakage")
    print("="*70)

    return not has_leakage and not has_leakage_bal


if __name__ == '__main__':
    check_balanced_data_leakage()

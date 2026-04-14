"""
Balanced evaluation utilities.

Provides balanced train/val/test splits to ensure fair evaluation.
"""
import random
from typing import Tuple, Dict, Optional
from data.dataset import TrafficDataset, load_cicids_data


def load_balanced_data(
    json_path: str,
    segment_len: int = 100,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_balance_ratio: float = 1.0,  # 1:1, 2:1, or None (no balance)
    seed: int = 42
) -> Tuple[TrafficDataset, TrafficDataset, TrafficDataset]:
    """Load data with balanced train and test sets.

    Args:
        json_path: path to processed JSON
        segment_len: max packets per flow
        train_ratio: fraction for training
        val_ratio: fraction for validation
        test_balance_ratio: benign:malicious ratio for test set (1.0 = 1:1, 2.0 = 2:1, None = no balance)
        seed: random seed

    Returns:
        (train_ds, val_ds, test_ds)
    """
    random.seed(seed)

    # Load with 1:1 balance for training
    train_ds, val_ds, test_ds = load_cicids_data(
        json_path,
        segment_len=segment_len,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        balance_cfg={
            'enabled': True,
            'benign_to_malicious': 1.0,
            'max_benign': None,
            'max_malicious': None
        },
        strategy='stratified',
        seed=seed
    )

    print(f"\n[Data] Train: {len(train_ds)} samples (balanced 1:1)")
    print(f"[Data] Val:   {len(val_ds)} samples (balanced 1:1)")
    print(f"[Data] Test:  {len(test_ds)} samples (ratio={test_balance_ratio if test_balance_ratio else 'original'})")

    # If test_balance_ratio specified, rebalance test set
    if test_balance_ratio is not None:
        from collections import Counter

        # Separate test samples by label
        benign_samples = [s for s in test_ds.samples if s['label'] == 0]
        attack_samples = [s for s in test_ds.samples if s['label'] == 1]

        print(f"\n[Data] Original test: benign={len(benign_samples)}, attack={len(attack_samples)}")

        # Balance test set
        if test_balance_ratio == 1.0:
            # 1:1 balance
            target_benign = len(attack_samples)
        else:
            # Custom ratio
            target_benign = int(len(attack_samples) * test_balance_ratio)

        if len(benign_samples) > target_benign:
            benign_samples = random.sample(benign_samples, target_benign)

        balanced_test_samples = benign_samples + attack_samples
        random.shuffle(balanced_test_samples)

        # Create new test dataset
        test_ds = TrafficDataset.__new__(TrafficDataset)
        test_ds.segment_len = segment_len
        test_ds.attack_label = 1
        test_ds.samples = balanced_test_samples

        final_counts = Counter(s['label'] for s in test_ds.samples)
        print(f"[Data] Balanced test: benign={final_counts[0]}, attack={final_counts[1]}, "
              f"ratio={final_counts[0]/max(final_counts[1],1):.1f}:1")

    return train_ds, val_ds, test_ds

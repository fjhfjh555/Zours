"""
Deduplicated dataset loader to prevent data leakage.

Removes duplicate samples before splitting into train/val/test.
"""
import json
import random
from typing import Dict, List, Tuple
from collections import defaultdict


def load_and_deduplicate(json_path: str) -> Tuple[List[Dict], List[Dict]]:
    """Load data and remove duplicates.

    Returns:
        (benign_samples, attack_samples) - deduplicated
    """
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Deduplication function
    def remove_duplicates(samples: List[Dict]) -> List[Dict]:
        seen = set()
        unique_samples = []

        for sample in samples:
            # Create a hashable key based on seq_feature
            seq_key = tuple(tuple(pkt) for pkt in sample['seq_feature'])

            if seq_key not in seen:
                seen.add(seq_key)
                unique_samples.append(sample)

        return unique_samples

    benign_samples = remove_duplicates(data.get('benign', []))
    attack_samples = remove_duplicates(data.get('attack', []))

    print(f"[Dedup] Original benign: {len(data.get('benign', []))}")
    print(f"[Dedup] Unique benign: {len(benign_samples)} "
          f"(removed {len(data.get('benign', [])) - len(benign_samples)} duplicates)")

    print(f"[Dedup] Original attack: {len(data.get('attack', []))}")
    print(f"[Dedup] Unique attack: {len(attack_samples)} "
          f"(removed {len(data.get('attack', [])) - len(attack_samples)} duplicates)")

    return benign_samples, attack_samples


def load_deduplicated_cicids_data(
    json_path: str,
    segment_len: int = 100,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    balance_ratio: float = 1.0,
    seed: int = 42
) -> Tuple:
    """Load CIC-IDS2017 data with deduplication and balancing.

    Args:
        json_path: path to processed JSON
        segment_len: max packets per flow
        train_ratio: fraction for training
        val_ratio: fraction for validation
        balance_ratio: benign:malicious ratio (1.0 = 1:1)
        seed: random seed

    Returns:
        (train_ds, val_ds, test_ds) - TrafficDataset objects
    """
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from data.dataset import TrafficDataset

    random.seed(seed)

    # Load and deduplicate
    benign_samples, attack_samples = load_and_deduplicate(json_path)

    # Balance if needed
    if balance_ratio == 1.0:
        # 1:1 balance
        target_benign = len(attack_samples)
        if len(benign_samples) > target_benign:
            benign_samples = random.sample(benign_samples, target_benign)
    elif balance_ratio is not None:
        # Custom ratio
        target_benign = int(len(attack_samples) * balance_ratio)
        if len(benign_samples) > target_benign:
            benign_samples = random.sample(benign_samples, target_benign)

    # Add labels
    for s in benign_samples:
        s['label'] = 0
    for s in attack_samples:
        s['label'] = 1

    # Shuffle
    random.shuffle(benign_samples)
    random.shuffle(attack_samples)

    # Split each class separately (stratified)
    n_ben = len(benign_samples)
    n_atk = len(attack_samples)

    ben_train = benign_samples[:int(n_ben * train_ratio)]
    ben_val = benign_samples[int(n_ben * train_ratio):int(n_ben * (train_ratio + val_ratio))]
    ben_test = benign_samples[int(n_ben * (train_ratio + val_ratio)):]

    atk_train = attack_samples[:int(n_atk * train_ratio)]
    atk_val = attack_samples[int(n_atk * train_ratio):int(n_atk * (train_ratio + val_ratio))]
    atk_test = attack_samples[int(n_atk * (train_ratio + val_ratio)):]

    train_data = ben_train + atk_train
    val_data = ben_val + atk_val
    test_data = ben_test + atk_test

    # Shuffle each split
    random.shuffle(train_data)
    random.shuffle(val_data)
    random.shuffle(test_data)

    print(f"\n[Data] Train: {len(train_data)} samples")
    print(f"[Data] Val:   {len(val_data)} samples")
    print(f"[Data] Test:  {len(test_data)} samples")

    # Print per-split class distribution
    from collections import Counter
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for name, data_list in [('Train', train_data), ('Val', val_data), ('Test', test_data)]:
        counts = Counter(s['label'] for s in data_list)
        print(f"  {name}: benign={counts.get(0, 0)}, attack={counts.get(1, 0)}")

    # Create TrafficDataset objects
    def make_ds(samples):
        ds = TrafficDataset.__new__(TrafficDataset)
        ds.segment_len = segment_len
        ds.attack_label = 1
        ds.samples = samples
        return ds

    return make_ds(train_data), make_ds(val_data), make_ds(test_data)


def verify_no_leakage(train_ds, val_ds, test_ds):
    """Verify that there is no data leakage between splits."""

    def get_keys(dataset):
        keys = set()
        for s in dataset.samples:
            seq_key = tuple(tuple(pkt) for pkt in s['seq_feature'])
            keys.add(seq_key)
        return keys

    train_keys = get_keys(train_ds)
    val_keys = get_keys(val_ds)
    test_keys = get_keys(test_ds)

    train_val = train_keys & val_keys
    train_test = train_keys & test_keys
    val_test = val_keys & test_keys

    print(f"\n[Verify] Train-Val duplicates: {len(train_val)}")
    print(f"[Verify] Train-Test duplicates: {len(train_test)}")
    print(f"[Verify] Val-Test duplicates: {len(val_test)}")

    if train_val or train_test or val_test:
        print("[Verify] WARNING: Still have duplicates!")
        return False
    else:
        print("[Verify] SUCCESS: No duplicates found!")
        return True


if __name__ == '__main__':
    # Test the deduplicated loader
    print("Testing deduplicated data loader...")
    print("="*70)

    train_ds, val_ds, test_ds = load_deduplicated_cicids_data(
        'save/processed/cicids2017_tuesday.json',
        segment_len=100,
        train_ratio=0.6,
        val_ratio=0.2,
        balance_ratio=1.0,
        seed=42
    )

    print("\n" + "="*70)
    print("Verifying no data leakage...")
    print("="*70)
    verify_no_leakage(train_ds, val_ds, test_ds)

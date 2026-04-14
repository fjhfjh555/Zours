"""
Unified data split manager.

Ensures ALL modules (training, evaluation, baselines, diagnostics)
use the EXACT SAME train/val/test split.

How it works:
1. First call generates the split and saves split indices to disk
2. All subsequent calls load the same indices
3. No module can accidentally use a different split
"""
import os
import json
import random
import hashlib
import torch
from typing import Tuple, Optional
from data.dataset import TrafficDataset
from data.feature_extractor import pad_seq_feature


SPLIT_CACHE_DIR = "save/splits"


def _get_split_key(json_path: str, seed: int = 42, balance_ratio: float = 1.0) -> str:
    """Generate a unique key for this split configuration."""
    config_str = f"{json_path}|seed={seed}|balance={balance_ratio}"
    return hashlib.md5(config_str.encode()).hexdigest()[:12]


def get_unified_split(
    json_path: str,
    segment_len: int = 100,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    balance_ratio: float = 1.0,
    seed: int = 42,
    force_resplit: bool = False,
) -> Tuple[TrafficDataset, TrafficDataset, TrafficDataset]:
    """Get train/val/test split. All modules MUST call this function.

    Returns:
        (train_ds, val_ds, test_ds)
    """
    os.makedirs(SPLIT_CACHE_DIR, exist_ok=True)
    split_key = _get_split_key(json_path, seed, balance_ratio)
    cache_path = os.path.join(SPLIT_CACHE_DIR, f"split_{split_key}.json")

    # Try loading cached split
    if not force_resplit and os.path.exists(cache_path):
        return _load_from_cache(cache_path, json_path, segment_len)

    # Generate new split with deduplication
    print(f"  [SplitManager] Generating new deduplicated split (key={split_key})")
    train_ds, val_ds, test_ds = _generate_split(
        json_path, segment_len, train_ratio, val_ratio, balance_ratio, seed
    )

    # Cache the split indices
    _save_cache(cache_path, train_ds, val_ds, test_ds)

    return train_ds, val_ds, test_ds


def _generate_split(
    json_path: str, segment_len: int,
    train_ratio: float, val_ratio: float,
    balance_ratio: float, seed: int
) -> Tuple[TrafficDataset, TrafficDataset, TrafficDataset]:
    """Generate deduplicated + balanced split."""
    random.seed(seed)

    with open(json_path, 'r') as f:
        data = json.load(f)

    benign_all = [{**s, 'label': 0} for s in data.get('benign', [])]
    attack_all = [{**s, 'label': 1} for s in data.get('attack', [])]

    print(f"  [SplitManager] Raw - Benign: {len(benign_all)}, Attack: {len(attack_all)}")

    # --- Deduplicate by seq_feature hash ---
    def deduplicate(samples):
        seen = set()
        unique = []
        dup_count = 0
        for s in samples:
            key = tuple(tuple(pkt) for pkt in s['seq_feature'])
            if key not in seen:
                seen.add(key)
                unique.append(s)
            else:
                dup_count += 1
        return unique, dup_count

    benign_all, ben_dup = deduplicate(benign_all)
    attack_all, atk_dup = deduplicate(attack_all)
    print(f"  [SplitManager] Dedup - Benign: {len(benign_all)} (-{ben_dup}), Attack: {len(attack_all)} (-{atk_dup})")

    # --- Balance ---
    if balance_ratio and len(benign_all) > len(attack_all) * balance_ratio:
        target = int(len(attack_all) * balance_ratio)
        random.shuffle(benign_all)
        benign_all = benign_all[:target]

    print(f"  [SplitManager] Balanced - Benign: {len(benign_all)}, Attack: {len(attack_all)}")

    # --- Stratified split ---
    random.shuffle(benign_all)
    random.shuffle(attack_all)

    def split_list(lst, train_r, val_r):
        n = len(lst)
        n_train = int(n * train_r)
        n_val = int(n * val_r)
        return lst[:n_train], lst[n_train:n_train + n_val], lst[n_train + n_val:]

    ben_train, ben_val, ben_test = split_list(benign_all, train_ratio, val_ratio)
    atk_train, atk_val, atk_test = split_list(attack_all, train_ratio, val_ratio)

    train_data = ben_train + atk_train
    val_data = ben_val + atk_val
    test_data = ben_test + atk_test

    random.shuffle(train_data)
    random.shuffle(val_data)
    random.shuffle(test_data)

    print(f"  [SplitManager] Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")

    # Verify no leakage
    _verify_no_leakage(train_data, val_data, test_data)

    def make_ds(samples):
        ds = TrafficDataset.__new__(TrafficDataset)
        ds.segment_len = segment_len
        ds.attack_label = 1
        ds.samples = samples
        return ds

    return make_ds(train_data), make_ds(val_data), make_ds(test_data)


def _verify_no_leakage(train, val, test):
    """Verify no duplicate seq_features across splits."""
    def get_keys(data):
        return set(tuple(tuple(pkt) for pkt in s['seq_feature']) for s in data)

    train_keys = get_keys(train)
    val_keys = get_keys(val)
    test_keys = get_keys(test)

    tv_overlap = train_keys & val_keys
    tt_overlap = train_keys & test_keys
    vt_overlap = val_keys & test_keys

    if tv_overlap or tt_overlap or vt_overlap:
        print(f"  [SplitManager] WARNING: Leakage detected! "
              f"train-val: {len(tv_overlap)}, train-test: {len(tt_overlap)}, val-test: {len(vt_overlap)}")
    else:
        print(f"  [SplitManager] Verified: No data leakage across splits")


def _save_cache(cache_path, train_ds, val_ds, test_ds):
    """Save split indices to disk."""
    cache = {
        'train': [_sample_hash(s) for s in train_ds.samples],
        'val': [_sample_hash(s) for s in val_ds.samples],
        'test': [_sample_hash(s) for s in test_ds.samples],
        'train_len': len(train_ds.samples),
        'val_len': len(val_ds.samples),
        'test_len': len(test_ds.samples),
    }
    with open(cache_path, 'w') as f:
        json.dump(cache, f)
    print(f"  [SplitManager] Split cached to {cache_path}")


def _sample_hash(sample):
    """Create a stable hash for a sample based on seq_feature."""
    key = tuple(tuple(pkt) for pkt in sample['seq_feature'])
    return hashlib.md5(str(key).encode()).hexdigest()[:16]


def _load_from_cache(cache_path, json_path, segment_len):
    """Load split that matches the cached indices."""
    with open(cache_path, 'r') as f:
        cache = json.load(f)

    with open(json_path, 'r') as f:
        data = json.load(f)

    all_samples = []
    for s in data.get('benign', []):
        all_samples.append({**s, 'label': 0})
    for s in data.get('attack', []):
        all_samples.append({**s, 'label': 1})

    # Build hash -> sample mapping
    hash_to_sample = {}
    for s in all_samples:
        h = _sample_hash(s)
        hash_to_sample[h] = s

    def build_ds(hashes):
        samples = []
        for h in hashes:
            if h in hash_to_sample:
                samples.append(hash_to_sample[h])
        ds = TrafficDataset.__new__(TrafficDataset)
        ds.segment_len = segment_len
        ds.attack_label = 1
        ds.samples = samples
        return ds

    train_ds = build_ds(cache['train'])
    val_ds = build_ds(cache['val'])
    test_ds = build_ds(cache['test'])

    print(f"  [SplitManager] Loaded cached split: "
          f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    return train_ds, val_ds, test_ds

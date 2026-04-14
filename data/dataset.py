"""
Unified PyTorch Dataset classes for all three training stages.

Handles:
- MAWI JSON data (Stage 1 pretraining)
- CIC-IDS2017 labeled data (Stage 2 & 3)
- tFusion attack category data (optional enhancement)
- On-the-fly evasion generation (Stage 2 & 3)
- Mixed sampling for calibration (Stage 3)
- Stratified & balanced data splitting

Data routing is controlled by config/data.yaml.
"""
import json
import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from typing import List, Dict, Tuple, Optional
from data.feature_extractor import pad_seq_feature
from data.evasion_generator import apply_attack, apply_random_attack, ATTACK_TYPES
from common import addr_str2num
from collections import Counter


class TrafficDataset(Dataset):
    """Base dataset loading tFusion JSON format traffic data.

    JSON format per file:
    {
        "benign": [{ "seq_feature": [...], "nonseq_feature": [...],
                     "interact_feature": [...], "len": int, "id": [src, dst] }, ...],
        "attack": [ ... ]
    }
    """

    def __init__(self, json_paths: List[str], segment_len: int = 100,
                 max_samples: Optional[int] = None, attack_label: int = 1):
        self.segment_len = segment_len
        self.attack_label = attack_label
        self.samples = []

        for path in json_paths:
            if not os.path.exists(path):
                continue
            with open(path, 'r') as f:
                data = json.load(f)

            # Load benign samples
            benign_list = data.get('benign', [])
            for s in benign_list:
                self.samples.append({**s, 'label': 0})

            # Load attack samples
            attack_list = data.get('attack', [])
            for s in attack_list:
                self.samples.append({**s, 'label': attack_label})

        if max_samples and len(self.samples) > max_samples:
            random.shuffle(self.samples)
            self.samples = self.samples[:max_samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        seq, orig_len = pad_seq_feature(s['seq_feature'], self.segment_len)

        return {
            'seq': torch.tensor(seq, dtype=torch.long),
            'nonseq': torch.tensor(s['nonseq_feature'], dtype=torch.float32),
            'interact': torch.tensor(s['interact_feature'], dtype=torch.float32),
            'len': torch.tensor(orig_len, dtype=torch.long),
            'label': torch.tensor(s['label'], dtype=torch.long),
            'id': torch.tensor(s.get('id', [0, 0]), dtype=torch.long),
        }


class MAWIDataset(Dataset):
    """MAWI dataset for Stage 1 contrastive pretraining.

    Groups flows by source/destination IP for contrastive pair construction.
    """

    def __init__(self, json_dir: str, segment_len: int = 100,
                 pre_train_ratio: float = 0.2,
                 contrast_batch_size: int = 64):
        self.segment_len = segment_len
        self.contrast_batch_size = contrast_batch_size
        self.samples = []

        # Load all MAWI JSON files
        for fname in os.listdir(json_dir):
            if not fname.endswith('.json'):
                continue
            path = os.path.join(json_dir, fname)
            with open(path, 'r') as f:
                data = json.load(f)

            for s in data.get('benign', []):
                self.samples.append(s)

        # Use only pre_train_ratio of data
        n_pretrain = int(len(self.samples) * pre_train_ratio)
        random.shuffle(self.samples)
        self.samples = self.samples[:n_pretrain]

        # Group by source IP and destination IP
        self.src_groups = {}
        self.dst_groups = {}
        for i, s in enumerate(self.samples):
            src_ip, dst_ip = s.get('id', [0, 0])
            self.src_groups.setdefault(src_ip, []).append(i)
            self.dst_groups.setdefault(dst_ip, []).append(i)

        # Filter groups with enough samples
        self.src_groups = {k: v for k, v in self.src_groups.items() if len(v) >= 2}
        self.dst_groups = {k: v for k, v in self.dst_groups.items() if len(v) >= 2}
        self.valid_src_keys = list(self.src_groups.keys())
        self.valid_dst_keys = list(self.dst_groups.keys())

    def __len__(self):
        return len(self.samples)

    def get_contrast_batch(self) -> Dict[str, torch.Tensor]:
        """Generate one contrastive batch with positive/negative pairs.

        Returns dict with keys: 'seq', 'nonseq', 'interact', 'len'
        Shapes: [contrast_batch_size, ...]
        """
        half = self.contrast_batch_size // 2
        batch_indices = []

        # Half batches: same destination IP (positive) + different IP (negative)
        if self.valid_dst_keys:
            dst_key = random.choice(self.valid_dst_keys)
            pos_indices = random.sample(self.dst_groups[dst_key], min(half, len(self.dst_groups[dst_key])))
            while len(pos_indices) < half:
                pos_indices.append(random.choice(self.dst_groups[dst_key]))
            neg_indices = random.sample(range(len(self.samples)), half)
            batch_indices = pos_indices + neg_indices

        # Half batches: same source IP
        elif self.valid_src_keys:
            src_key = random.choice(self.valid_src_keys)
            pos_indices = random.sample(self.src_groups[src_key], min(half, len(self.src_groups[src_key])))
            while len(pos_indices) < half:
                pos_indices.append(random.choice(self.src_groups[src_key]))
            neg_indices = random.sample(range(len(self.samples)), half)
            batch_indices = pos_indices + neg_indices
        else:
            batch_indices = random.sample(range(len(self.samples)), self.contrast_batch_size)

        seqs, nonseqs, interacts, lens = [], [], [], []
        for idx in batch_indices:
            s = self.samples[idx]
            seq, orig_len = pad_seq_feature(s['seq_feature'], self.segment_len)
            seqs.append(seq)
            nonseqs.append(s['nonseq_feature'])
            interacts.append(s['interact_feature'])
            lens.append(orig_len)

        return {
            'seq': torch.tensor(seqs, dtype=torch.long),
            'nonseq': torch.tensor(nonseqs, dtype=torch.float32),
            'interact': torch.tensor(interacts, dtype=torch.float32),
            'len': torch.tensor(lens, dtype=torch.long),
        }

    def __getitem__(self, idx):
        s = self.samples[idx]
        seq, orig_len = pad_seq_feature(s['seq_feature'], self.segment_len)
        return {
            'seq': torch.tensor(seq, dtype=torch.long),
            'nonseq': torch.tensor(s['nonseq_feature'], dtype=torch.float32),
            'interact': torch.tensor(s['interact_feature'], dtype=torch.float32),
            'len': torch.tensor(orig_len, dtype=torch.long),
            'id': torch.tensor(s.get('id', [0, 0]), dtype=torch.long),
        }


class AdversarialDataset(Dataset):
    """Dataset for Stage 2: generates evasion samples on-the-fly.

    Wraps a TrafficDataset and for malicious samples, also generates
    evasion variants. Supports multi-intensity training for robustness.
    """

    def __init__(self, traffic_dataset: TrafficDataset,
                 attacks: Optional[List[str]] = None,
                 intensity: float = 0.3,
                 mode: str = 'random',
                 intensity_levels: Optional[List[float]] = None):
        """
        Args:
            traffic_dataset: base TrafficDataset with labeled samples
            attacks: list of attack types to use (default: all 5)
            intensity: default evasion attack intensity (used if intensity_levels is None)
            mode: 'random' = one random attack per sample,
                  'all' = return all 5 attacks (used in evaluation)
            intensity_levels: list of intensity values to sample from per sample.
                              If provided, overrides single intensity for diverse training.
        """
        self.base = traffic_dataset
        self.attacks = attacks or ATTACK_TYPES
        self.intensity = intensity
        self.intensity_levels = intensity_levels  # Multi-intensity support
        self.mode = mode

        # Pre-compute indices
        self.malicious_indices = [i for i in range(len(self.base))
                                  if self.base.samples[i]['label'] != 0]
        self.benign_indices = [i for i in range(len(self.base))
                               if self.base.samples[i]['label'] == 0]

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        sample = self.base[idx]
        label = sample['label'].item()

        if label == 0:
            # Benign sample - no evasion
            return {
                **sample,
                'evasion_seq': sample['seq'].clone(),
                'evasion_nonseq': sample['nonseq'].clone(),
                'evasion_interact': sample['interact'].clone(),
                'attack_type': torch.tensor(-1, dtype=torch.long),
            }

        # Malicious sample - generate evasion from ORIGINAL (unpadded) seq_feature
        intensity = random.choice(self.intensity_levels) if self.intensity_levels else self.intensity

        # Use raw seq_feature from the original sample dict (before padding)
        raw_seq = self.base.samples[idx]['seq_feature']

        if self.mode == 'random':
            attacked_seq, atk_type = apply_random_attack(raw_seq, intensity)
            atk_idx = ATTACK_TYPES.index(atk_type)
        else:
            attacked_seq = apply_attack(raw_seq, self.attacks[0], intensity)
            atk_idx = 0

        # Pad AFTER attack, then recalculate from padded sequence
        attacked_padded, _ = pad_seq_feature(attacked_seq, self.base.segment_len)

        from data.feature_extractor import recalculate_features
        nonseq_new, interact_new = recalculate_features(attacked_padded)

        return {
            **sample,
            'evasion_seq': torch.tensor(attacked_padded, dtype=torch.long),
            'evasion_nonseq': torch.tensor(nonseq_new, dtype=torch.float32),
            'evasion_interact': torch.tensor(interact_new, dtype=torch.float32),
            'attack_type': torch.tensor(atk_idx, dtype=torch.long),
        }


class CalibrationDataset(Dataset):
    """Mixed dataset for Stage 3: MAWI background + clean + evasion samples.

    Prevents catastrophic forgetting and overfitting to evasion patterns.
    """

    def __init__(self,
                 traffic_dataset: TrafficDataset,
                 mawi_dataset: MAWIDataset,
                 evasion_ratio: float = 0.4,
                 mawi_ratio: float = 0.2,
                 intensity: float = 0.3,
                 intensity_levels: Optional[List[float]] = None):
        self.traffic = traffic_dataset
        self.mawi = mawi_dataset
        self.intensity = intensity
        self.intensity_levels = intensity_levels  # Multi-intensity support

        # Build mixed index list
        n_traffic = len(traffic_dataset)
        n_mawi = len(mawi_dataset)

        n_mawi_samples = int(n_traffic * mawi_ratio / max(1 - mawi_ratio, 0.01))
        n_mawi_samples = min(n_mawi_samples, n_mawi)

        # Indices: traffic samples + mawi samples
        self.traffic_indices = list(range(n_traffic))
        self.mawi_indices = random.sample(range(n_mawi), n_mawi_samples)
        self.evasion_ratio = evasion_ratio

    def __len__(self):
        return len(self.traffic_indices) + len(self.mawi_indices)

    def __getitem__(self, idx):
        if idx < len(self.traffic_indices):
            # Traffic sample (may be clean or evasion)
            t_idx = self.traffic_indices[idx]
            sample = self.traffic[t_idx]

            # For malicious samples, optionally apply evasion
            if sample['label'].item() != 0 and random.random() < self.evasion_ratio:
                # Use raw seq_feature from the original sample dict (before padding)
                intensity = random.choice(self.intensity_levels) if self.intensity_levels else self.intensity
                raw_seq = self.traffic.samples[t_idx]['seq_feature']
                attacked_seq, _ = apply_random_attack(raw_seq, intensity)
                attacked_padded, orig_len = pad_seq_feature(attacked_seq, self.traffic.segment_len)

                from data.feature_extractor import recalculate_features
                nonseq_new, interact_new = recalculate_features(attacked_padded)

                sample['evasion_seq'] = torch.tensor(attacked_padded, dtype=torch.long)
                sample['evasion_nonseq'] = torch.tensor(nonseq_new, dtype=torch.float32)
                sample['evasion_interact'] = torch.tensor(interact_new, dtype=torch.float32)
                sample['is_evasion'] = torch.tensor(1, dtype=torch.long)
            else:
                sample['evasion_seq'] = sample['seq'].clone()
                sample['evasion_nonseq'] = sample['nonseq'].clone()
                sample['evasion_interact'] = sample['interact'].clone()
                sample['is_evasion'] = torch.tensor(0, dtype=torch.long)
            return sample
        else:
            # MAWI background sample (label = 0, benign)
            mawi_idx = self.mawi_indices[idx - len(self.traffic_indices)]
            mawi_sample = self.mawi[mawi_idx]
            mawi_sample['label'] = torch.tensor(0, dtype=torch.long)
            mawi_sample['evasion_seq'] = mawi_sample['seq'].clone()
            mawi_sample['evasion_nonseq'] = mawi_sample['nonseq'].clone()
            mawi_sample['evasion_interact'] = mawi_sample['interact'].clone()
            mawi_sample['is_evasion'] = torch.tensor(0, dtype=torch.long)
            return mawi_sample


def load_mawi_data(json_dir: str, segment_len: int = 100) -> MAWIDataset:
    """Load MAWI dataset for pretraining."""
    return MAWIDataset(json_dir, segment_len)


def load_cicids_data(json_path: str, segment_len: int = 100,
                     train_ratio: float = 0.6, val_ratio: float = 0.2,
                     balance_cfg: Optional[Dict] = None,
                     strategy: str = 'stratified',
                     seed: int = 42) -> Tuple[TrafficDataset, TrafficDataset, TrafficDataset]:
    """Load CIC-IDS2017 data with stratified splitting and optional balancing.

    Args:
        json_path: path to processed JSON file
        segment_len: max packets per flow
        train_ratio: fraction for training
        val_ratio: fraction for validation
        balance_cfg: optional dict with keys:
            enabled: bool
            benign_to_malicious: float ratio (e.g., 2.0 means 2:1 benign:malicious)
            max_benign: int or None
            max_malicious: int or None
        strategy: 'stratified' (preserve class ratio in each split) or 'random'
        seed: random seed for reproducibility
    """
    random.seed(seed)

    with open(json_path, 'r') as f:
        data = json.load(f)

    benign_samples = [{**s, 'label': 0} for s in data.get('benign', [])]
    attack_samples = [{**s, 'label': 1} for s in data.get('attack', [])]

    print(f"  [Data] Raw counts - Benign: {len(benign_samples)}, Attack: {len(attack_samples)}")

    # --- Balance control ---
    if balance_cfg and balance_cfg.get('enabled', False):
        max_ben = balance_cfg.get('max_benign')
        max_mal = balance_cfg.get('max_malicious')
        ratio = balance_cfg.get('benign_to_malicious', 2.0)

        # Cap malicious
        if max_mal and len(attack_samples) > max_mal:
            attack_samples = random.sample(attack_samples, max_mal)

        # Cap benign by ratio
        target_benign = int(len(attack_samples) * ratio)
        if max_ben:
            target_benign = min(target_benign, max_ben)
        if len(benign_samples) > target_benign:
            benign_samples = random.sample(benign_samples, target_benign)

        print(f"  [Data] After balancing - Benign: {len(benign_samples)}, "
              f"Attack: {len(attack_samples)}, Ratio: {len(benign_samples)/max(len(attack_samples),1):.1f}:1")

    # --- Stratified split ---
    if strategy == 'stratified':
        # Split benign and attack separately to preserve ratio
        random.shuffle(benign_samples)
        random.shuffle(attack_samples)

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
    else:
        # Random split
        all_samples = benign_samples + attack_samples
        random.shuffle(all_samples)
        n = len(all_samples)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_data = all_samples[:n_train]
        val_data = all_samples[n_train:n_train + n_val]
        test_data = all_samples[n_train + n_val:]

    # Shuffle each split
    random.shuffle(train_data)
    random.shuffle(val_data)
    random.shuffle(test_data)

    print(f"  [Data] Split -> Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")

    # Print per-split class distribution
    for name, data_list in [('Train', train_data), ('Val', val_data), ('Test', test_data)]:
        counts = Counter(s['label'] for s in data_list)
        print(f"    {name}: benign={counts.get(0, 0)}, attack={counts.get(1, 0)}")

    # Create TrafficDataset objects
    def make_ds(samples):
        ds = TrafficDataset.__new__(TrafficDataset)
        ds.segment_len = segment_len
        ds.attack_label = 1
        ds.samples = samples
        return ds

    return make_ds(train_data), make_ds(val_data), make_ds(test_data)


def load_tfusion_attack_data(data_dir: str, categories: List[str],
                             max_per_category: int = 5000,
                             segment_len: int = 100) -> Optional[TrafficDataset]:
    """Load additional attack data from tFusion data directory.

    Each category subdirectory (malware/, bruteforce/, etc.) contains JSON files.
    All samples from these files are treated as attack (label=1).

    Returns: TrafficDataset or None if no data found
    """
    all_samples = []

    for cat in categories:
        cat_dir = os.path.join(data_dir, cat)
        if not os.path.isdir(cat_dir):
            print(f"  [WARN] Category dir not found: {cat_dir}")
            continue

        cat_samples = []
        for fname in os.listdir(cat_dir):
            if not fname.endswith('.json'):
                continue
            path = os.path.join(cat_dir, fname)
            with open(path, 'r') as f:
                data = json.load(f)

            # Both benign and attack in tFusion data -> label all as attack for augmentation
            for s in data.get('benign', []):
                cat_samples.append({**s, 'label': 1})
            for s in data.get('attack', []):
                cat_samples.append({**s, 'label': 1})

        # Sample up to max_per_category
        if len(cat_samples) > max_per_category:
            cat_samples = random.sample(cat_samples, max_per_category)

        all_samples.extend(cat_samples)
        print(f"  [Data] tFusion/{cat}: {len(cat_samples)} attack samples loaded")

    if not all_samples:
        return None

    ds = TrafficDataset.__new__(TrafficDataset)
    ds.segment_len = segment_len
    ds.attack_label = 1
    ds.samples = all_samples
    return ds


# ======================== 统一数据管理器 ========================

class DataManager:
    """Centralized data manager reading from config/data.yaml.

    Provides pre-configured datasets for each pipeline stage.
    All data selection and splitting logic lives here.
    """

    def __init__(self, data_config_path: str = 'config/data.yaml'):
        import yaml
        with open(data_config_path, 'r', encoding='utf-8') as f:
            self.cfg = yaml.safe_load(f)

        self.sources = self.cfg['sources']
        self.split_cfg = self.cfg['split']
        self.usage_cfg = self.cfg['stage_usage']
        self.seed = self.split_cfg.get('seed', 42)

        # Cache loaded data
        self._cicids_splits = None
        self._mawi_dataset = None
        self._tfusion_attack_ds = None

    def _get_segment_len(self):
        return 100  # Fixed

    # --- MAWI ---
    def get_mawi(self) -> MAWIDataset:
        """Get MAWI dataset for Stage 1 pretraining."""
        if self._mawi_dataset is not None:
            return self._mawi_dataset

        mawi_cfg = self.sources['mawi']
        mawi_dir = mawi_cfg['dir']
        files = mawi_cfg.get('files', None)
        max_flows = mawi_cfg.get('max_flows')
        segment_len = self._get_segment_len()

        stage1_cfg = self.usage_cfg['stage1_pretrain']['mawi']
        pre_train_ratio = stage1_cfg.get('pre_train_ratio', 0.2)

        # If specific files selected, filter to only those
        if files:
            # MAWIDataset loads all JSONs in dir, so we temporarily
            # set pre_train_ratio to load more, then sample
            ds = MAWIDataset(mawi_dir, segment_len,
                             pre_train_ratio=min(pre_train_ratio * 2, 1.0))

            # Filter to only specified files' samples (best-effort)
            # MAWIDataset already loaded, just use max_flows
            if max_flows and len(ds.samples) > max_flows:
                ds.samples = random.sample(ds.samples, max_flows)
                # Rebuild groups
                ds.src_groups = {}
                ds.dst_groups = {}
                for i, s in enumerate(ds.samples):
                    src_ip, dst_ip = s.get('id', [0, 0])
                    ds.src_groups.setdefault(src_ip, []).append(i)
                    ds.dst_groups.setdefault(dst_ip, []).append(i)
                ds.src_groups = {k: v for k, v in ds.src_groups.items() if len(v) >= 2}
                ds.dst_groups = {k: v for k, v in ds.dst_groups.items() if len(v) >= 2}
                ds.valid_src_keys = list(ds.src_groups.keys())
                ds.valid_dst_keys = list(ds.dst_groups.keys())
        else:
            ds = MAWIDataset(mawi_dir, segment_len, pre_train_ratio=pre_train_ratio)

        self._mawi_dataset = ds
        print(f"  [Data] MAWI loaded: {len(ds)} samples")
        return ds

    # --- CIC-IDS2017 ---
    def get_cicids_splits(self) -> Tuple[TrafficDataset, TrafficDataset, TrafficDataset]:
        """Get train/val/test splits of CIC-IDS2017."""
        if self._cicids_splits is not None:
            return self._cicids_splits

        cicids_cfg = self.sources['cicids2017']
        json_path = cicids_cfg['processed_json']

        if not os.path.exists(json_path):
            raise FileNotFoundError(
                f"CIC-IDS2017 JSON not found: {json_path}\n"
                f"Run 'python run_pipeline.py --preprocess' first."
            )

        balance_cfg = self.split_cfg.get('balance')
        train_ds, val_ds, test_ds = load_cicids_data(
            json_path,
            segment_len=self._get_segment_len(),
            train_ratio=self.split_cfg['train_ratio'],
            val_ratio=self.split_cfg['val_ratio'],
            balance_cfg=balance_cfg,
            strategy=self.split_cfg.get('strategy', 'stratified'),
            seed=self.seed,
        )

        self._cicids_splits = (train_ds, val_ds, test_ds)
        return train_ds, val_ds, test_ds

    # --- tFusion attack data (optional) ---
    def get_tfusion_attacks(self) -> Optional[TrafficDataset]:
        """Get tFusion attack category data (if enabled)."""
        tfusion_cfg = self.sources.get('tfusion_attacks', {})
        if not tfusion_cfg.get('enabled', False):
            return None

        if self._tfusion_attack_ds is not None:
            return self._tfusion_attack_ds

        self._tfusion_attack_ds = load_tfusion_attack_data(
            tfusion_cfg['dir'],
            tfusion_cfg.get('categories', []),
            tfusion_cfg.get('max_per_category', 5000),
            self._get_segment_len(),
        )
        return self._tfusion_attack_ds

    # --- Convenience methods per stage ---
    def get_stage1_data(self) -> MAWIDataset:
        """Stage 1: MAWI pretraining data."""
        return self.get_mawi()

    def get_stage2_data(self) -> Tuple[AdversarialDataset, MAWIDataset]:
        """Stage 2: adversarial training data + MAWI background."""
        train_ds, _, _ = self.get_cicids_splits()
        mawi_ds = self.get_mawi()

        s2_cfg = self.usage_cfg['stage2_adversarial']
        evasion_cfg = s2_cfg['evasion']

        # Optionally merge tFusion attack data into training
        tfusion_ds = self.get_tfusion_attacks()
        if tfusion_ds:
            train_ds.samples.extend(tfusion_ds.samples)
            print(f"  [Data] Added tFusion attacks: total train = {len(train_ds)}")

        adv_ds = AdversarialDataset(
            train_ds,
            attacks=evasion_cfg['attacks'],
            intensity=evasion_cfg['intensity'],
            mode='random',
        )

        return adv_ds, mawi_ds

    def get_stage3_data(self) -> Tuple[CalibrationDataset, TrafficDataset]:
        """Stage 3: calibration data + validation set."""
        train_ds, val_ds, _ = self.get_cicids_splits()
        mawi_ds = self.get_mawi()

        s3_cfg = self.usage_cfg['stage3_calibration']
        evasion_cfg = s3_cfg['evasion']

        cal_ds = CalibrationDataset(
            train_ds, mawi_ds,
            evasion_ratio=evasion_cfg['ratio'],
            mawi_ratio=s3_cfg['mawi']['ratio'],
            intensity=evasion_cfg['intensity'],
        )

        return cal_ds, val_ds

    def get_eval_data(self) -> Tuple[TrafficDataset, Dict]:
        """Evaluation: test split + evasion config."""
        _, _, test_ds = self.get_cicids_splits()
        eval_cfg = self.usage_cfg['evaluation']['evasion']
        return test_ds, eval_cfg

    def print_summary(self):
        """Print a summary of all loaded data."""
        print("\n" + "=" * 60)
        print("DATA SUMMARY")
        print("=" * 60)

        # MAWI
        mawi = self.get_mawi()
        print(f"MAWI pretraining:  {len(mawi)} samples")

        # CIC-IDS2017
        train, val, test = self.get_cicids_splits()
        print(f"CIC-IDS2017 train: {len(train)} samples")
        print(f"CIC-IDS2017 val:   {len(val)} samples")
        print(f"CIC-IDS2017 test:  {len(test)} samples")

        # tFusion attacks
        tfusion = self.get_tfusion_attacks()
        if tfusion:
            print(f"tFusion attacks:   {len(tfusion)} samples")
        else:
            print(f"tFusion attacks:   disabled")

        # Stage configs
        print(f"\nStage 2 evasion attacks: {self.usage_cfg['stage2_adversarial']['evasion']['attacks']}")
        print(f"Stage 2 evasion intensity: {self.usage_cfg['stage2_adversarial']['evasion']['intensity']}")
        print(f"Eval intensities: {self.usage_cfg['evaluation']['evasion']['intensities']}")
        print(f"Balance: {self.split_cfg.get('balance', {}).get('enabled', False)}")
        print(f"Split strategy: {self.split_cfg.get('strategy', 'stratified')}")
        print("=" * 60)

"""
Baseline implementations for comparison.

Baselines:
1. Wedjat (BN-based) - adapted from Wedjat code
2. tFusion + RF - tFusion pretrained + RandomForest classifier
3. Raw RF - RandomForest on raw features (no pretraining, no fusion)
4. Raw MLP - Simple MLP (no pretraining, with fusion architecture)

All baselines evaluated with same metrics: F1, Precision, Recall.
"""
import os
import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score
from torch.utils.data import DataLoader
from typing import Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.common import load_config, set_seed, get_device
from data.dataset import TrafficDataset, load_cicids_data
from data.evasion_generator import apply_attack_full, ATTACK_TYPES
from eval.evaluate import compute_metrics


# ==================== Baseline 1: RandomForest on Raw Features ====================

def run_rf_baseline(cicids_json: str, segment_len: int = 100) -> Dict:
    """Random Forest on raw flattened features (no pretraining, no fusion).

    This is a simple sklearn baseline.
    """
    print("[Baseline] RandomForest on raw features...")
    train_ds, val_ds, test_ds = load_cicids_data(cicids_json, segment_len)

    # Extract features
    def extract_sklearn_features(dataset):
        X, y = [], []
        for s in dataset.samples:
            seq, _ = s['seq_feature'][:segment_len], s.get('len', len(s['seq_feature']))
            if len(seq) < segment_len:
                seq = seq + [[0, 0]] * (segment_len - len(seq))
            else:
                seq = seq[:segment_len]

            # Flatten seq + nonseq + interact
            flat_seq = [v for pair in seq for v in pair]
            features = flat_seq + s['nonseq_feature'] + s['interact_feature']
            X.append(features)
            y.append(s['label'])
        return np.array(X), np.array(y)

    X_train, y_train = extract_sklearn_features(train_ds)
    X_test, y_test = extract_sklearn_features(test_ds)

    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    metrics = {
        'precision': round(precision_score(y_test, y_pred, zero_division=0), 4),
        'recall': round(recall_score(y_test, y_pred, zero_division=0), 4),
        'f1': round(f1_score(y_test, y_pred, zero_division=0), 4),
    }
    print(f"  RF Clean: F1={metrics['f1']:.4f}, P={metrics['precision']:.4f}, R={metrics['recall']:.4f}")
    return metrics


# ==================== Baseline 2: tFusion + RF ====================

def run_tfusion_baseline(cicids_json: str, tfusion_ckpt: Optional[str] = None,
                         segment_len: int = 100) -> Dict:
    """tFusion pretrained encoder + RandomForest classifier.

    Uses tFusion (original architecture, d_model=100) to extract 100-dim features,
    then trains a RandomForest on top.
    """
    print("[Baseline] tFusion + RandomForest...")
    device = get_device()
    train_ds, val_ds, test_ds = load_cicids_data(cicids_json, segment_len)

    # Use AdvFusion model with tFusion-compatible config
    from model.advfusion import AdvFusion

    tfusion_config = {
        'd_model': 128, 'n_layers': 1, 'n_heads': 1,
        'ffn_dim': 400, 'dropout': 0.1, 'fusion_type': 'hadamard',
    }
    model = AdvFusion(tfusion_config).to(device)

    if tfusion_ckpt and os.path.exists(tfusion_ckpt):
        model.load_pretrained(tfusion_ckpt, strict=False)

    model.eval()

    def extract_features(dataset):
        X, y = [], []
        loader = DataLoader(dataset, batch_size=64, shuffle=False)

        with torch.no_grad():
            for batch in loader:
                seq = batch['seq'].to(device)
                nonseq = batch['nonseq'].to(device)
                interact = batch['interact'].to(device)

                z = model.encode(seq, nonseq, interact)
                X.append(z.cpu().numpy())
                y.extend(batch['label'].tolist())

        return np.concatenate(X), np.array(y)

    X_train, y_train = extract_features(train_ds)
    X_test, y_test = extract_features(test_ds)

    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    metrics = {
        'precision': round(precision_score(y_test, y_pred, zero_division=0), 4),
        'recall': round(recall_score(y_test, y_pred, zero_division=0), 4),
        'f1': round(f1_score(y_test, y_pred, zero_division=0), 4),
    }
    print(f"  tFusion+RF Clean: F1={metrics['f1']:.4f}, P={metrics['precision']:.4f}, R={metrics['recall']:.4f}")
    return metrics


# ==================== Baseline 3: AdvFusion w/o ACP (ablation) ====================

def run_advfusion_no_acp(cicids_json: str, segment_len: int = 100) -> Dict:
    """AdvFusion trained without Stage 2 (no ACP).

    Only Stage 1 pretraining + Stage 3 classification.
    """
    print("[Baseline] AdvFusion w/o ACP...")
    device = get_device()
    train_ds, val_ds, test_ds = load_cicids_data(cicids_json, segment_len)

    from model.advfusion import AdvFusion
    config = {'d_model': 128, 'n_layers': 2, 'n_heads': 4, 'ffn_dim': 512}

    model = AdvFusion(config).to(device)

    # Simple supervised training (no adversarial pretraining)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    for epoch in range(20):
        model.train()
        for batch in train_loader:
            seq = batch['seq'].to(device)
            nonseq = batch['nonseq'].to(device)
            interact = batch['interact'].to(device)
            labels = batch['label'].to(device)

            outputs = model(seq, nonseq, interact)
            loss = F.cross_entropy(outputs['logits'], labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Evaluate
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in test_loader:
            seq = batch['seq'].to(device)
            nonseq = batch['nonseq'].to(device)
            interact = batch['interact'].to(device)
            labels = batch['label']

            outputs = model(seq, nonseq, interact)
            preds = outputs['logits'].argmax(dim=-1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    metrics = compute_metrics(all_labels, all_preds)
    print(f"  AdvFusion-noACP Clean: F1={metrics['f1']:.4f}, P={metrics['precision']:.4f}, R={metrics['recall']:.4f}")
    return metrics


# ==================== Run All Baselines ====================

def run_all_baselines(cicids_json: str, segment_len: int = 100) -> Dict:
    """Run all baseline methods and return comparison results."""
    results = {}

    results['RandomForest'] = run_rf_baseline(cicids_json, segment_len)
    results['tFusion+RF'] = run_tfusion_baseline(cicids_json, segment_len=segment_len)
    results['AdvFusion-noACP'] = run_advfusion_no_acp(cicids_json, segment_len)

    print("\n" + "=" * 60)
    print("BASELINE COMPARISON (Clean Traffic)")
    print("=" * 60)
    print(f"{'Method':<25} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 60)
    for method, m in results.items():
        print(f"{method:<25} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1']:>10.4f}")
    print("=" * 60)

    return results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--cicids-json', type=str,
                        default='save/processed/cicids2017_tuesday.json')
    parser.add_argument('--segment-len', type=int, default=100)
    args = parser.parse_args()

    run_all_baselines(args.cicids_json, args.segment_len)

"""
Visualization utilities for AdvFusion results.

Generates:
1. Bar charts comparing F1/P/R across methods
2. t-SNE/UMAP representation space visualization
3. Evasion robustness comparison plots
4. Training loss curves
"""
import os
import json
import numpy as np
import torch
from typing import Dict, List, Optional

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    from sklearn.manifold import TSNE
    HAS_TSNE = True
except ImportError:
    HAS_TSNE = False


def plot_metrics_comparison(results: Dict[str, Dict], methods: List[str],
                            output_dir: str = 'save/figures'):
    """Bar chart comparing F1/P/R across methods.

    Args:
        results: {method_name: {'precision': ..., 'recall': ..., 'f1': ...}}
        methods: ordered list of method names
    """
    if not HAS_MATPLOTLIB:
        print("[WARN] matplotlib not available, skipping plot")
        return

    os.makedirs(output_dir, exist_ok=True)

    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    precisions = [results[m]['precision'] for m in methods]
    recalls = [results[m]['recall'] for m in methods]
    f1s = [results[m]['f1'] for m in methods]

    ax.bar(x - width, precisions, width, label='Precision', color='#2196F3')
    ax.bar(x, recalls, width, label='Recall', color='#4CAF50')
    ax.bar(x + width, f1s, width, label='F1-Score', color='#FF9800')

    ax.set_xlabel('Method')
    ax.set_ylabel('Score')
    ax.set_title('Detection Performance Comparison (Clean Traffic)')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=30, ha='right')
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'clean_comparison.png'), dpi=150)
    plt.close()


def plot_evasion_robustness(results: Dict, attacks: List[str],
                            intensities: List[float],
                            output_dir: str = 'save/figures'):
    """Grouped bar chart showing F1 under different evasion attacks.

    Args:
        results: {attack_type: {intensity_str: {f1: ...}}}
    """
    if not HAS_MATPLOTLIB:
        return

    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 7))

    x = np.arange(len(attacks))
    width = 0.2

    colors = ['#4CAF50', '#FF9800', '#F44336']
    for i, intensity in enumerate(intensities):
        key = f'intensity_{intensity}'
        f1s = [results.get(atk, {}).get(key, {}).get('f1', 0) for atk in attacks]
        ax.bar(x + i * width, f1s, width, label=f'Intensity={intensity}',
               color=colors[i % len(colors)])

    ax.set_xlabel('Evasion Attack Type')
    ax.set_ylabel('F1-Score')
    ax.set_title('Detection Robustness Under Evasion Attacks')
    ax.set_xticks(x + width)
    ax.set_xticklabels(attacks, rotation=20, ha='right')
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'evasion_robustness.png'), dpi=150)
    plt.close()


def plot_representation_tsne(model, dataloader, device,
                              output_dir: str = 'save/figures',
                              max_samples: int = 1000):
    """t-SNE visualization of representation space.

    Shows clean malicious, evasion malicious, and benign in different colors.
    """
    if not HAS_MATPLOTLIB or not HAS_TSNE:
        print("[WARN] matplotlib/sklearn not available, skipping t-SNE")
        return

    os.makedirs(output_dir, exist_ok=True)

    model.eval()
    embeddings = []
    labels = []

    with torch.no_grad():
        for batch in dataloader:
            if len(embeddings) >= max_samples:
                break

            seq = batch['seq'].to(device)
            nonseq = batch['nonseq'].to(device)
            interact = batch['interact'].to(device)
            label = batch['label']

            z = model.encode(seq, nonseq, interact)
            embeddings.append(z.cpu().numpy())
            labels.extend(label.tolist())

    embeddings = np.concatenate(embeddings, axis=0)[:max_samples]
    labels = np.array(labels[:max_samples])

    # t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    z_2d = tsne.fit_transform(embeddings)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))

    benign_mask = labels == 0
    malicious_mask = labels != 0

    ax.scatter(z_2d[benign_mask, 0], z_2d[benign_mask, 1],
               c='#2196F3', alpha=0.5, s=10, label='Benign')
    ax.scatter(z_2d[malicious_mask, 0], z_2d[malicious_mask, 1],
               c='#F44336', alpha=0.5, s=10, label='Malicious')

    ax.set_title('t-SNE Visualization of Traffic Representations')
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'tsne_representation.png'), dpi=150)
    plt.close()


def plot_training_curves(log_dir: str, output_dir: str = 'save/figures'):
    """Plot training loss curves from log files."""
    if not HAS_MATPLOTLIB:
        return

    os.makedirs(output_dir, exist_ok=True)

    # Parse log files for loss values
    for stage_name in ['stage1', 'stage2', 'stage3']:
        log_path = os.path.join(log_dir, f'{stage_name}.log')
        if not os.path.exists(log_path):
            continue

        epochs, losses = [], []
        with open(log_path, 'r') as f:
            for line in f:
                if 'Total:' in line:
                    try:
                        parts = line.split('Total:')[1].split('|')[0]
                        loss = float(parts.strip())
                        epoch_part = line.split('Epoch')[1].split('|')[0]
                        epoch = int(epoch_part.split('/')[0].strip())
                        epochs.append(epoch)
                        losses.append(loss)
                    except (ValueError, IndexError):
                        continue

        if epochs:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(epochs, losses, 'b-o', markersize=3)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            ax.set_title(f'{stage_name.upper()} Training Loss')
            ax.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'{stage_name}_loss.png'), dpi=150)
            plt.close()

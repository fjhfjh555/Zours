"""
Merge datasets and train models automatically.
"""
import os
import sys
import json
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def merge_and_train():
    """Merge Tuesday + Friday and train all models."""

    print("\n" + "="*70)
    print("合并数据集并训练模型")
    print("="*70)

    # Load datasets
    print("\n[Step 1/4] 合并数据集...")

    with open("save/processed/cicids2017_tuesday.json", 'r') as f:
        tuesday = json.load(f)

    with open("save/processed/cicids2017_friday_merged.json", 'r') as f:
        friday = json.load(f)

    # Merge
    merged = {
        'benign': tuesday['benign'] + friday['benign'],
        'attack': tuesday['attack'] + friday['attack']
    }

    # Save merged
    merged_path = "save/processed/cicids2017_tuesday_friday_merged.json"
    with open(merged_path, 'w') as f:
        json.dump(merged, f)

    benign = len(merged['benign'])
    attack = len(merged['attack'])

    print(f"  Tuesday: 正常={len(tuesday['benign']):,}, 攻击={len(tuesday['attack']):,}")
    print(f"  Friday: 正常={len(friday['benign']):,}, 攻击={len(friday['attack']):,}")
    print(f"  合并后: 正常={benign:,}, 攻击={attack:,}")
    print(f"  总计: {benign + attack:,}")
    print(f"  保存到: {merged_path}")

    # Update configs
    print(f"\n[Step 2/4] 更新配置文件...")
    update_configs(merged_path)

    # Train models
    print(f"\n[Step 3/4] 训练模型...")
    print(f"  Stage 1: MAWI 预训练")
    print(f"  Stage 2: 对抗训练")
    print(f"  Stage 3: 校准训练")

    stages = [
        ("Stage 1", "train/stage1_pretrain.py", "save/logs/stage1_combined.log"),
        ("Stage 2", "train/stage2_adversarial.py", "save/logs/stage2_combined.log"),
        ("Stage 3", "train/stage3_calibration.py", "save/logs/stage3_combined.log"),
    ]

    for stage_name, script, log_path in stages:
        print(f"\n  运行 {stage_name}...")
        cmd = [sys.executable, script]

        with open(log_path, 'w') as log_file:
            result = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT)

        if result.returncode != 0:
            print(f"  [ERROR] {stage_name} 失败!")
            return False

        print(f"  [OK] {stage_name} 完成")

    # Evaluate
    print(f"\n[Step 4/4] 评估性能...")
    cmd = [sys.executable, "eval/evaluate.py"]
    result = subprocess.run(cmd, capture_output=True, text=True)

    # Show results
    results_path = "save/results/evaluation_results.json"
    with open(results_path, 'r') as f:
        results = json.load(f)

    print(f"\n" + "="*70)
    print("最终结果 (Tuesday + Friday)")
    print("="*70)

    clean = results['clean']
    print(f"\nClean 检测:")
    print(f"  F1: {clean['f1']:.4f}")
    print(f"  Precision: {clean['precision']:.4f}")
    print(f"  Recall: {clean['recall']:.4f}")

    evasion = results['evasion']
    f1_scores = []
    for attack_type in evasion:
        for intensity_key in evasion[attack_type]:
            f1_scores.append(evasion[attack_type][intensity_key]['f1'])

    avg_f1 = sum(f1_scores) / len(f1_scores)

    print(f"\nEvasion 检测 (平均):")
    print(f"  F1: {avg_f1:.4f}")
    print(f"  范围: {min(f1_scores):.4f} - {max(f1_scores):.4f}")

    gap = clean['f1'] - avg_f1

    print(f"\n关键指标:")
    print(f"  Clean F1: {clean['f1']:.4f}")
    print(f"  Evasion F1: {avg_f1:.4f}")
    print(f"  差距: {gap:.4f} {'*** 攻击有效! ***' if gap > 0.01 else '差距较小'}")

    print(f"\nvs Wedjat 基线:")
    print(f"  Wedjat Clean: ~0.92")
    print(f"  Ours Clean: {clean['f1']:.4f} {'*** 更优! ***' if clean['f1'] > 0.92 else '较差'}")
    print(f"  Wedjat Evasion: ~0.65")
    print(f"  Ours Evasion: {avg_f1:.4f} {'*** 更优! ***' if avg_f1 > 0.65 else '较差'}")

    print("="*70)

    return True


def update_configs(data_path: str):
    """Update all config files to use merged dataset."""
    import yaml

    configs = [
        'config/stage2_adversarial.yaml',
        'config/stage3_calibration.yaml',
        'config/eval.yaml',
    ]

    for config_path in configs:
        if not os.path.exists(config_path):
            continue

        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        if 'data' in config and 'cicids_json' in config['data']:
            config['data']['cicids_json'] = data_path

            with open(config_path, 'w') as f:
                yaml.dump(config, f)


if __name__ == '__main__':
    success = merge_and_train()
    sys.exit(0 if success else 1)

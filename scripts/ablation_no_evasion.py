"""
Ablation study: Train without evasion attacks to compare.

This will help us understand if the evasion attack training is working.
"""
import os
import sys
import yaml
import shutil
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def create_no_evasion_config():
    """Create config files without evasion training."""

    print("\n" + "="*70)
    print("消融实验: 不使用规避攻击训练")
    print("="*70)

    # Backup original configs
    configs_to_backup = [
        'config/stage2_adversarial.yaml',
        'config/stage3_calibration.yaml',
    ]

    backup_dir = "config/backup_ablation"
    os.makedirs(backup_dir, exist_ok=True)

    print("\n[Step 1/4] 备份原始配置...")
    for config_path in configs_to_backup:
        if os.path.exists(config_path):
            backup_path = os.path.join(backup_dir, os.path.basename(config_path))
            shutil.copy(config_path, backup_path)
            print(f"  备份: {config_path} -> {backup_path}")

    # Modify Stage 2 config: disable evasion
    print(f"\n[Step 2/4] 修改Stage 2配置（禁用规避攻击）...")
    stage2_path = "config/stage2_adversarial.yaml"
    with open(stage2_path, 'r') as f:
        stage2_config = yaml.safe_load(f)

    # Set evasion_malicious_ratio to 0
    original_evasion_ratio = stage2_config['data']['evasion_malicious_ratio']
    stage2_config['data']['evasion_malicious_ratio'] = 0.0
    print(f"  原始evasion_malicious_ratio: {original_evasion_ratio}")
    print(f"  修改为: 0.0 (禁用规避攻击)")

    with open(stage2_path, 'w') as f:
        yaml.dump(stage2_config, f)

    # Modify Stage 3 config: disable evasion
    print(f"\n[Step 3/4] 修改Stage 3配置（禁用规避攻击）...")
    stage3_path = "config/stage3_calibration.yaml"
    with open(stage3_path, 'r') as f:
        stage3_config = yaml.safe_load(f)

    # Stage 3 uses 'evasion_ratio' instead of 'evasion_malicious_ratio'
    original_evasion_ratio = stage3_config['data']['evasion_ratio']
    stage3_config['data']['evasion_ratio'] = 0.0
    print(f"  原始evasion_ratio: {original_evasion_ratio}")
    print(f"  修改为: 0.0 (禁用规避攻击)")

    # Also disable evasion classification loss
    original_evasion_cls_weight = stage3_config['loss']['evasion_cls_weight']
    stage3_config['loss']['evasion_cls_weight'] = 0.0
    print(f"  原始evasion_cls_weight: {original_evasion_cls_weight}")
    print(f"  修改为: 0.0 (禁用规避分类损失)")

    with open(stage3_path, 'w') as f:
        yaml.dump(stage3_config, f)

    print(f"\n[Step 4/4] 配置修改完成！")
    print(f"\n下一步: 运行训练脚本")
    print(f"  1. python train/stage2_adversarial.py")
    print(f"  2. python train/stage3_calibration.py")
    print(f"  3. python eval/evaluate.py")
    print(f"\n训练完成后，运行恢复脚本:")
    print(f"  python scripts/restore_configs.py")

    return True


def restore_configs():
    """Restore original configs."""

    print("\n" + "="*70)
    print("恢复原始配置")
    print("="*70)

    backup_dir = "config/backup_ablation"

    if not os.path.exists(backup_dir):
        print(f"\n[ERROR] 备份目录不存在: {backup_dir}")
        return False

    configs_to_restore = [
        ('config/stage2_adversarial.yaml', 'config/backup_ablation/stage2_adversarial.yaml'),
        ('config/stage3_calibration.yaml', 'config/backup_ablation/stage3_calibration.yaml'),
    ]

    print(f"\n恢复配置文件...")
    for config_path, backup_path in configs_to_restore:
        if os.path.exists(backup_path):
            shutil.copy(backup_path, config_path)
            print(f"  恢复: {config_path}")
        else:
            print(f"  [WARNING] 备份不存在: {backup_path}")

    print(f"\n配置已恢复！")
    return True


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='消融实验配置管理')
    parser.add_argument('--restore', action='store_true',
                        help='恢复原始配置')

    args = parser.parse_args()

    if args.restore:
        success = restore_configs()
    else:
        success = create_no_evasion_config()

    sys.exit(0 if success else 1)

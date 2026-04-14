#!/usr/bin/env python
"""
Simple progress monitor for Friday processing.
"""
import os
import time
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def simple_monitor():
    """Monitor Friday processing progress."""

    log_file = "save/logs/friday_robust.log"
    output_file = "save/processed/cicids2017_friday_merged.json"

    print("\n" + "="*70)
    print("FRIDAY 处理监控")
    print("="*70)
    print("\n按 Ctrl+C 停止监控\n")

    try:
        while not os.path.exists(output_file):
            if os.path.exists(log_file):
                with open(log_file, 'r') as f:
                    lines = f.readlines()

                # Show last few lines
                for line in reversed(lines[-5:]):
                    if '✓' in line or '阶段' in line or '完成' in line:
                        print(f"\r{line.strip()}")
                    elif 'packets extracted' in line or '构建:' in line or '加载:' in line:
                        print(f"\r{line.strip()}")
                    break

            time.sleep(10)

        print(f"\n\n✓ 处理完成!")

        # Show results
        import json
        with open(output_file, 'r') as f:
            data = json.load(f)

        benign = len(data['benign'])
        attack = len(data['attack'])
        total = benign + attack

        print(f"\n最终结果:")
        print(f"  正常样本: {benign:,}")
        print(f"  攻击样本: {attack:,}")
        print(f"  总样本数: {total:,}")

        if attack > 0:
            print(f"\n✓✓✓ 成功！获取 {attack:,} 个攻击样本")
        else:
            print(f"\n✗ 失败：没有攻击样本")

    except KeyboardInterrupt:
        print(f"\n\n监控已停止")
        print(f"处理仍在后台继续...")


if __name__ == '__main__':
    simple_monitor()

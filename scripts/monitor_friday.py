#!/usr/bin/env python
"""
Monitor Friday complete processing and show progress.
"""
import os
import time
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def monitor_progress():
    """Monitor Friday processing progress."""

    log_file = "save/logs/friday_complete.log"
    output_file = "save/processed/cicids2017_friday_merged.json"

    print("\n" + "="*70)
    print("FRIDAY 完整处理监控")
    print("="*70)
    print("\n正在处理: 8.23GB PCAP 文件")
    print("目标: 获取所有攻击样本")
    print("预计时间: 40-60 分钟")
    print("="*70 + "\n")

    last_packets = 0
    start_time = time.time()

    try:
        while not os.path.exists(output_file):
            if os.path.exists(log_file):
                with open(log_file, 'r') as f:
                    lines = f.readlines()

                # Find latest packet count
                for line in reversed(lines):
                    if 'packets extracted' in line:
                        try:
                            parts = line.split('...')[-1].strip().split()
                            if len(parts) >= 4:
                                packets_str = parts[0].replace(',', '')
                                packets = int(packets_str)

                                if packets != last_packets:
                                    elapsed = time.time() - start_time
                                    rate = packets / elapsed if elapsed > 0 else 0

                                    # Estimate total (from previous run, ~11M packets)
                                    total_est = 11000000
                                    progress = packets / total_est * 100

                                    print(f"\r[{time.strftime('%H:%M:%S')}] "
                                          f"进度: {packets:,} / {total_est:,} "
                                          f"({progress:.1f}%) | "
                                          f"速度: {rate:.0f} 包/秒 | "
                                          f"耗时: {elapsed/60:.1f} 分钟    ",
                                          end='', flush=True)
                                    last_packets = packets
                                break
                        except (ValueError, IndexError):
                            pass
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

        print(f"\n数据集统计:")
        print(f"  正常样本: {benign:,}")
        print(f"  攻击样本: {attack:,}")
        print(f"  总样本数: {total:,}")
        print(f"  比例: {benign/max(attack,1):.2f}:1")

        if attack > 0:
            print(f"\n✓ 成功获取 {attack:,} 个攻击样本!")
            print(f"  攻击类型: Botnet, DDoS, PortScan")
        else:
            print(f"\n✗ 警告: 没有攻击样本!")

        return attack > 0

    except KeyboardInterrupt:
        print("\n\n监控已停止")
        return False


if __name__ == '__main__':
    monitor_progress()

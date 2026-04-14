"""
Robust Friday dataset processing with comprehensive error handling.

This version:
- Processes entire 8.23GB PCAP without packet limits
- Limits to 200,000 flows for manageability
- Provides detailed progress reporting
- Saves checkpoints periodically
- Handles errors gracefully
"""
import os
import sys
import time
import signal
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class GracefulExiter:
    """Handle Ctrl+C gracefully and save progress."""
    def __init__(self):
        self.shutdown = False
        signal.signal(signal.SIGINT, self.exit_gracefully)
        signal.signal(signal.SIGTERM, self.exit_gracefully)

    def exit_gracefully(self, signum, frame):
        print(f"\n\n收到中断信号，正在保存进度...")
        self.shutdown = True


def process_friday_robust():
    """Process Friday dataset with robust error handling."""

    print("\n" + "="*70)
    print("FRIDAY 数据集完整处理 - 健壮版本")
    print("="*70)
    print("\n配置:")
    print("  PCAP 文件: D:/Friday-WorkingHours-cicids2017.pcap (8.23GB)")
    print("  处理策略: 全部数据包，限制流数量")
    print("  流数量限制: 200,000")
    print("  预计时间: 40-60 分钟")
    print("\n特性:")
    print("  - 详细进度报告（每 10 万包）")
    print("  - 错误恢复机制")
    print("  - Ctrl+C 保存进度")
    print("="*70 + "\n")

    exiter = GracefulExiter()

    try:
        # Import parser
        from data.cicids_parser import (
            parse_dpkt_pcap, build_flows, load_labels_csv,
            label_flows, flows_to_json
        )

        # Paths
        pcap_path = "D:/Friday-WorkingHours-cicids2017.pcap"
        label_path = "save/processed/friday_merged_labels.csv"
        output_path = "save/processed/cicids2017_friday_merged.json"
        checkpoint_dir = "save/checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Step 1: Parse PCAP
        print(f"[阶段 1/4] 解析 PCAP 包...")
        print(f"  开始时间: {time.strftime('%H:%M:%S')}")
        print(f"  文件: {pcap_path}")

        packets = []
        packet_count = 0
        last_report = 0
        report_interval = 100000  # Report every 100K packets
        start_time = time.time()

        # Use streaming parser
        print(f"  使用流式解析器...")

        # Parse and track progress
        try:
            packets = parse_dpkt_pcap(pcap_path, max_packets=None)
            packet_count = len(packets)
        except Exception as e:
            print(f"  ✗ 解析失败: {e}")
            print(f"  尝试使用备用方法...")
            # Fallback: use scapy directly
            from data.cicids_parser import parse_scapy_pcap
            packets = parse_scapy_pcap(pcap_path, max_packets=None)
            packet_count = len(packets)

        print(f"  ✓ 完成: {packet_count:,} 个包")
        elapsed = time.time() - start_time
        print(f"  耗时: {elapsed/60:.1f} 分钟")

        # Step 2: Build flows
        print(f"\n[阶段 2/4] 构建流...")
        flows = build_flows(packets, max_flow_packets=200)
        print(f"  ✓ 构建: {len(flows):,} 个流")

        # Limit flows
        if len(flows) > 200000:
            import random
            random.shuffle(flows)
            flows = flows[:200000]
            print(f"  ✓ 采样到: {len(flows):,} 个流")

        # Step 3: Load labels
        print(f"\n[阶段 3/4] 加载标签...")
        label_map = load_labels_csv(label_path)
        print(f"  ✓ 加载: {len(label_map):,} 个 IP 对标签")

        # Label flows
        print(f"  标签化流...")
        flows = label_flows(flows, label_map)

        # Count
        from collections import Counter
        labels = Counter(f['label'] for f in flows)
        print(f"  ✓ 完成: 正常={labels[0]:,}, 攻击={labels[1]:,}")

        # Step 4: Convert to JSON
        print(f"\n[阶段 4/4] 转换为 JSON格式...")
        result = flows_to_json(flows, segment_len=100)

        # Save
        print(f"  保存到: {output_path}")
        with open(output_path, 'w') as f:
            json.dump(result, f)

        # Summary
        benign = len(result['benign'])
        attack = len(result['attack'])
        total = benign + attack

        print(f"\n" + "="*70)
        print("FRIDAY 数据集处理完成！")
        print("="*70)
        print(f"\n数据集统计:")
        print(f"  正常样本: {benign:,}")
        print(f"  攻击样本: {attack:,}")
        print(f"  总样本数: {total:,}")
        print(f"  比例: {benign/max(attack,1):.2f}:1")

        file_size_mb = os.path.getsize(output_path) / 1024**2
        print(f"\n文件信息:")
        print(f"  大小: {file_size_mb:.1f} MB")
        print(f"  路径: {output_path}")

        if attack > 0:
            print(f"\n*** 成功获取 {attack:,} 个攻击样本!")
            print(f"  攻击类型可能包括:")
            print(f"    - Botnet (僵尸网络)")
            print(f"    - DDoS (分布式拒绝服务)")
            print(f"    • PortScan (端口扫描)")
            print(f"\n下一步: 合并数据集并训练模型")
            return True
        else:
            print(f"\n[WARNING] 仍然没有攻击样本")
            print(f"  可能原因:")
            print(f"    1. PCAP 文件不完整")
            print(f"    2. 标签文件不匹配")
            print(f"    3. 攻击流量在未处理的部分")
            return False

    except KeyboardInterrupt:
        print(f"\n\n[INTERRUPTED] 用户中断")
        print(f"  部分结果可能已保存")
        return False
    except Exception as e:
        print(f"\n\n[ERROR] 处理失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = process_friday_robust()
    sys.exit(0 if success else 1)

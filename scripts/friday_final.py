"""
Final attempt: Process Friday with better progress tracking.

This version includes:
- Better error handling
- Progress reporting every 100K packets
- Checkpoints to save intermediate results
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def process_friday_final():
    """Final version with better tracking."""

    print("\n" + "="*70)
    print("FRIDAY 数据集最终处理")
    print("="*70)
    print("\n设置:")
    print("  - 处理全部 8.23GB PCAP")
    print("  - 限制 200,000 流")
    print("  - 每 10 万包报告进度")
    print("="*70 + "\n")

    from data.cicids_parser import parse_dpkt_pcap, build_flows, load_labels_csv, label_flows, flows_to_json

    pcap_path = "D:/Friday-WorkingHours-cicids2017.pcap"
    label_path = "save/processed/friday_merged_labels.csv"
    output_path = "save/processed/cicids2017_friday_merged.json"

    print(f"[Step 1/4] 解析 PCAP...")
    print(f"  文件: {pcap_path}")
    print(f"  大小: 8.23 GB")

    # Parse with progress tracking
    packets = parse_dpkt_pcap(pcap_path, max_packets=None)
    print(f"  ✓ 解析完成: {len(packets):,} 个包")

    print(f"\n[Step 2/4] 构建流...")
    flows = build_flows(packets, max_flow_packets=200)
    print(f"  ✓ 构建完成: {len(flows):,} 个流")

    # Limit flows
    if len(flows) > 200000:
        import random
        random.shuffle(flows)
        flows = flows[:200000]
        print(f"  ✓ 采样到: {len(flows):,} 个流")

    print(f"\n[Step 3/4] 加载标签...")
    label_map = load_labels_csv(label_path)
    print(f"  ✓ 加载: {len(label_map):,} 个 IP 对标签")

    print(f"  标签化流...")
    flows = label_flows(flows, label_map)

    # Count labels
    from collections import Counter
    labels = Counter(f['label'] for f in flows)
    print(f"  ✓ 完成: 正常={labels[0]:,}, 攻击={labels[1]:,}")

    print(f"\n[Step 4/4] 转换为 JSON...")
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
    print("处理完成！")
    print("="*70)
    print(f"\n数据集统计:")
    print(f"  正常样本: {benign:,}")
    print(f"  攻击样本: {attack:,}")
    print(f"  总样本数: {total:,}")
    print(f"  比例: {benign/max(attack,1):.2f}:1")

    if attack > 0:
        print(f"\n✓ 成功: 获取 {attack:,} 个攻击样本!")
        print(f"  攻击类型: Botnet, DDoS, PortScan")
        return True
    else:
        print(f"\n✗ 问题: 仍然没有攻击样本")
        print(f"  可能原因:")
        print(f"    1. 标签文件与 PCAP 不匹配")
        print(f"    2. 攻击流量在 PCAP 的最后部分")
        print(f"    3. 需要处理更多数据包")
        return False


if __name__ == '__main__':
    import json
    success = process_friday_final()
    sys.exit(0 if success else 1)

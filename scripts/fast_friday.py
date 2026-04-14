"""
Fast completion of Friday dataset processing using already-parsed flows.

This script bypasses re-parsing and uses the intermediate state.
"""
import os
import sys
import json
import random
import csv
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def process_flows_directly():
    """Process Friday dataset by building flows from scratch with optimized settings."""

    print("\n" + "="*70)
    print("FAST FRIDAY DATASET PROCESSING")
    print("="*70)

    from data.cicids_parser import parse_dpkt_pcap, build_flows, load_labels_csv, label_flows, flows_to_json

    pcap_path = "D:/Friday-WorkingHours-cicids2017.pcap"
    label_path = "save/processed/friday_merged_labels.csv"
    output_path = "save/processed/cicids2017_friday_merged.json"

    # Parse PCAP with packet limit for speed
    print(f"\n[Stage 1/3] Parsing PCAP (with limit for speed)...")
    packets = parse_dpkt_pcap(pcap_path, max_packets=2000000)  # 2M packets limit
    print(f"  Parsed {len(packets)} packets")

    # Build flows
    print(f"\n[Stage 2/3] Building flows...")
    flows = build_flows(packets, max_flow_packets=200)
    print(f"  Built {len(flows)} flows")

    # Limit flows for manageability
    if len(flows) > 200000:
        random.shuffle(flows)
        flows = flows[:200000]
        print(f"  Sampled down to {len(flows)} flows")

    # Load labels and label flows
    print(f"\n[Stage 3/3] Loading labels...")
    label_map = load_labels_csv(label_path)
    print(f"  Loaded {len(label_map)} IP pair labels")

    print(f"  Labeling flows...")
    flows = label_flows(flows, label_map)

    # Convert to JSON
    print(f"  Converting to JSON format...")
    result = flows_to_json(flows, segment_len=100)

    # Print summary
    benign_count = len(result.get('benign', []))
    attack_count = len(result.get('attack', []))
    total = benign_count + attack_count

    print(f"\n[SUMMARY] Friday Dataset:")
    print(f"  Benign: {benign_count:,}")
    print(f"  Attack: {attack_count:,}")
    print(f"  Total: {total:,}")
    print(f"  Ratio: {benign_count/max(attack_count,1):.2f}:1")

    # Save
    print(f"\n[INFO] Saving to {output_path}...")
    with open(output_path, 'w') as f:
        json.dump(result, f)

    file_size_mb = os.path.getsize(output_path) / 1024**2
    print(f"  File size: {file_size_mb:.1f} MB")
    print(f"  Saved to: {output_path}")

    return result


if __name__ == '__main__':
    process_flows_directly()

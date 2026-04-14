"""
Continue Friday dataset processing from where it left off.

The PCAP parsing and flow building are done, just need to complete
the labeling and conversion to JSON.
"""
import os
import sys
import json
import random
import csv
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.cicids_parser import (
    build_flows, load_labels_csv, label_flows, flows_to_json
)


def continue_friday_processing():
    """Continue Friday processing from intermediate state."""

    print("\n" + "="*70)
    print("CONTINUING FRIDAY DATASET PROCESSING")
    print("="*70)

    # We need to re-parse (but it's fast since we can use max_flows limit)
    pcap_path = "D:/Friday-WorkingHours-cicids2017.pcap"
    label_path = "save/processed/friday_merged_labels.csv"
    output_path = "save/processed/cicids2017_friday_merged.json"

    print(f"\n[INFO] Re-processing with max_flows limit to speed up...")
    print(f"[INFO] PCAP: {pcap_path}")
    print(f"[INFO] Labels: {label_path}")
    print(f"[INFO] Output: {output_path}")

    # Use large scale but with reasonable limit
    result = parse_cicids2017(
        pcap_path=pcap_path,
        label_csv_path=label_path,
        output_path=output_path,
        segment_len=100,
        max_packets=None,
        max_flows=200000,  # Limit to 200K flows for manageability
        scale=None
    )

    # Print summary
    benign_count = len(result.get('benign', []))
    attack_count = len(result.get('attack', []))
    total = benign_count + attack_count

    print(f"\n[SUMMARY] Friday Dataset:")
    print(f"  Benign: {benign_count:,}")
    print(f"  Attack: {attack_count:,}")
    print(f"  Total: {total:,}")
    print(f"  Ratio: {benign_count/max(attack_count,1):.2f}:1")

    file_size_mb = os.path.getsize(output_path) / 1024**2
    print(f"  File size: {file_size_mb:.1f} MB")
    print(f"  Saved to: {output_path}")

    return result


# Import the parser function
from data.cicids_parser import parse_cicids2017

if __name__ == '__main__':
    continue_friday_processing()

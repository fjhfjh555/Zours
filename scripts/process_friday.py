"""
Process CIC-IDS2017 Friday dataset.

Friday dataset contains:
- Morning: Botnet, DDoS (part 1)
- Afternoon-PortScan: PortScan, DDoS (part 2)
- Afternoon-DDoS: DDoS (part 3)

This script processes all three parts and merges them.
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.cicids_parser import parse_cicids2017


def process_friday_dataset():
    """Process CIC-IDS2017 Friday dataset.

    Friday has one large PCAP file with 3 corresponding label files:
    - Morning: Botnet, DDoS
    - Afternoon-PortScan: PortScan, DDoS
    - Afternoon-DDoS: DDoS
    """

    print("\n" + "="*70)
    print("CIC-IDS2017 FRIDAY DATASET PROCESSING")
    print("="*70)

    base_dir = "D:/"
    output_dir = "save/processed"
    os.makedirs(output_dir, exist_ok=True)

    # Single PCAP file for all Friday
    pcap_path = os.path.join(base_dir, 'Friday-WorkingHours-cicids2017.pcap')
    output_path = os.path.join(output_dir, 'cicids2017_friday_merged.json')

    # Check if already processed
    if os.path.exists(output_path):
        print(f"[SKIP] Already processed: {output_path}")
        with open(output_path, 'r') as f:
            result = json.load(f)
        print(f"  Benign: {len(result.get('benign', []))}")
        print(f"  Attack: {len(result.get('attack', []))}")
        return result

    # Merge all three CSV label files
    merged_csv_path = os.path.join(output_dir, 'friday_merged_labels.csv')

    if not os.path.exists(merged_csv_path):
        print(f"[INFO] Merging 3 CSV label files...")
        merge_csv_labels(base_dir, merged_csv_path)
    else:
        print(f"[INFO] Using merged CSV: {merged_csv_path}")

    # Process with 'large' scale preset
    print(f"\n[INFO] Processing Friday PCAP (8.23GB)...")
    print(f"[INFO] Using 'large' scale preset (~200K flows)")
    print(f"[INFO] Estimated time: 20-40 minutes...")

    result = parse_cicids2017(
        pcap_path=pcap_path,
        label_csv_path=merged_csv_path,
        output_path=output_path,
        segment_len=100,
        scale='large',  # Use large preset for full dataset
    )

    # Print summary
    benign_count = len(result.get('benign', []))
    attack_count = len(result.get('attack', []))
    total = benign_count + attack_count

    print(f"\n[FINAL SUMMARY] Friday Dataset:")
    print(f"  Benign: {benign_count}")
    print(f"  Attack: {attack_count}")
    print(f"  Total: {total}")
    print(f"  Ratio: {benign_count/max(attack_count,1):.2f}:1")

    file_size_mb = os.path.getsize(output_path) / 1024**2
    print(f"  File size: {file_size_mb:.1f} MB")
    print(f"  Saved to: {output_path}")

    return result


def merge_csv_labels(base_dir: str, output_path: str):
    """Merge three Friday CSV label files into one."""
    import csv

    csv_files = [
        'TrafficLabelling/Friday-WorkingHours-Morning.pcap_ISCX.csv',
        'TrafficLabelling/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv',
        'TrafficLabelling/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv'
    ]

    all_rows = []
    headers = None

    for csv_file in csv_files:
        csv_path = os.path.join(base_dir, csv_file)

        if not os.path.exists(csv_path):
            print(f"[WARN] CSV not found: {csv_path}")
            continue

        print(f"[INFO] Reading {csv_file}...")

        with open(csv_path, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            if headers is None:
                headers = reader.fieldnames

            for row in reader:
                all_rows.append(row)

        print(f"  -> {len(all_rows)} total rows so far")

    # Write merged CSV
    print(f"[INFO] Writing merged CSV to {output_path}...")
    with open(output_path, 'w', encoding='utf-8-sig', newline='') as f:
        if headers:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(all_rows)

    print(f"[INFO] Merged {len(all_rows)} rows")


if __name__ == '__main__':
    process_friday_dataset()

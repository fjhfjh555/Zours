"""
Complete Friday dataset processing with correct settings.

Processes the entire 8.23GB PCAP file to get both benign AND attack samples.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def process_friday_complete():
    """Process Friday dataset completely - all packets, limited flows."""

    print("\n" + "="*70)
    print("COMPLETE FRIDAY DATASET PROCESSING")
    print("="*70)
    print("\nSettings:")
    print("  - Process ALL packets in PCAP (8.23GB)")
    print("  - Limit to 200,000 flows (manageable size)")
    print("  - This ensures we get both benign AND attack samples")
    print("\nEstimated time: 40-60 minutes")
    print("="*70 + "\n")

    from data.cicids_parser import parse_cicids2017

    result = parse_cicids2017(
        pcap_path="D:/Friday-WorkingHours-cicids2017.pcap",
        label_csv_path="save/processed/friday_merged_labels.csv",
        output_path="save/processed/cicids2017_friday_complete.json",
        segment_len=100,
        max_packets=None,      # Process ALL packets
        max_flows=200000,      # Limit flows for manageability
        scale=None
    )

    # Print summary
    benign_count = len(result.get('benign', []))
    attack_count = len(result.get('attack', []))
    total = benign_count + attack_count

    print(f"\n" + "="*70)
    print("FRIDAY DATASET PROCESSING COMPLETE!")
    print("="*70)
    print(f"\nDataset Summary:")
    print(f"  Benign: {benign_count:,}")
    print(f"  Attack: {attack_count:,}")
    print(f"  Total: {total:,}")
    print(f"  Ratio: {benign_count/max(attack_count,1):.2f}:1")

    if attack_count > 0:
        print(f"\n✓ SUCCESS: Got {attack_count:,} attack samples!")
        print(f"  This includes: Botnet, DDoS, PortScan attacks")
    else:
        print(f"\n✗ WARNING: Still no attack samples!")
        print(f"  This shouldn't happen with full PCAP processing")

    # Save as final version
    output_path = "save/processed/cicids2017_friday_complete.json"
    final_path = "save/processed/cicids2017_friday_merged.json"

    import shutil
    shutil.copy(output_path, final_path)

    file_size_mb = os.path.getsize(final_path) / 1024**2
    print(f"\nFile Info:")
    print(f"  Size: {file_size_mb:.1f} MB")
    print(f"  Path: {final_path}")

    print("="*70)

    return result


if __name__ == '__main__':
    process_friday_complete()

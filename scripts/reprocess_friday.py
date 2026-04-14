"""
Re-process Friday with correct settings: no packet limit, flow limit only.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def reprocess_friday_correctly():
    """Re-process Friday without packet limit, only flow limit."""

    print("\n" + "="*70)
    print("RE-PROCESSING FRIDAY (CORRECT SETTINGS)")
    print("="*70)
    print("\nSettings:")
    print("  - No packet limit (process all packets)")
    print("  - Max flows: 200,000 (for manageability)")
    print("  - This ensures we get both benign AND attack samples")

    from data.cicids_parser import parse_cicids2017

    result = parse_cicids2017(
        pcap_path="D:/Friday-WorkingHours-cicids2017.pcap",
        label_csv_path="save/processed/friday_merged_labels.csv",
        output_path="save/processed/cicids2017_friday_v2.json",
        segment_len=100,
        max_packets=None,  # No packet limit - process all
        max_flows=200000,  # But limit flows
        scale=None
    )

    # Print summary
    benign_count = len(result.get('benign', []))
    attack_count = len(result.get('attack', []))
    total = benign_count + attack_count

    print(f"\n[SUMMARY] Friday Dataset (v2):")
    print(f"  Benign: {benign_count:,}")
    print(f"  Attack: {attack_count:,}")
    print(f"  Total: {total:,}")
    print(f"  Ratio: {benign_count/max(attack_count,1):.2f}:1")

    if attack_count > 0:
        print(f"\n✓ SUCCESS: Got {attack_count:,} attack samples!")
    else:
        print(f"\n✗ PROBLEM: Still no attack samples!")

    # Save
    output_path = "save/processed/cicids2017_friday_v2.json"
    with open(output_path, 'w') as f:
        json.dump(result, f)

    # Use this as the final version
    import shutil
    final_path = "save/processed/cicids2017_friday_merged.json"
    shutil.copy(output_path, final_path)
    print(f"\n[INFO] Saved to: {final_path}")

    return result


if __name__ == '__main__':
    reprocess_friday_correctly()

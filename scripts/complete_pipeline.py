"""
Complete pipeline: Friday complete processing + merge + training + evaluation.
"""
import os
import sys
import time
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def monitor_and_pipeline():
    """Monitor Friday processing and run complete pipeline."""

    friday_output = "save/processed/cicids2017_friday_merged.json"
    log_file = "save/logs/friday_complete.log"

    print("\n" + "="*70)
    print("COMPLETE FRIDAY + TUESDAY PIPELINE")
    print("="*70)
    print("\nThis will:")
    print("  1. Process Friday dataset completely (8.23GB)")
    print("  2. Merge Tuesday + Friday")
    print("  3. Train models (Stage 1/2/3)")
    print("  4. Evaluate and compare with Wedjat")
    print("\nEstimated total time: 80-120 minutes")
    print("="*70 + "\n")

    # Monitor Friday processing
    print("[Step 1/4] Processing Friday dataset...")
    print("  This will take 40-60 minutes...")
    print("  Monitor: tail -f save/logs/friday_complete.log\n")

    last_packets = 0
    start_time = time.time()

    while not os.path.exists(friday_output):
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                lines = f.readlines()

            for line in reversed(lines[-10:]):
                if 'packets extracted' in line:
                    try:
                        parts = line.split('...')[-1].strip().split()
                        if len(parts) >= 4:
                            packets_str = parts[0].replace(',', '')
                            packets = int(packets_str)
                            if packets != last_packets:
                                elapsed = time.time() - start_time
                                rate = packets / elapsed if elapsed > 0 else 0
                                print(f"\r  Progress: {packets:,} packets ({rate:.0f} pkt/s, {elapsed/60:.1f} min)    ", end='', flush=True)
                                last_packets = packets
                    except:
                        pass
                    break

        time.sleep(15)

    print(f"\n\n✓ Friday processing complete!")

    # Show summary
    import json
    with open(friday_output, 'r') as f:
        data = json.load(f)

    benign = len(data['benign'])
    attack = len(data['attack'])
    total = benign + attack

    print(f"\nFriday Dataset:")
    print(f"  Benign: {benign:,}")
    print(f"  Attack: {attack:,}")
    print(f"  Total: {total:,}")

    if attack == 0:
        print("\n✗ ERROR: No attack samples found!")
        print("  This indicates a problem with the PCAP or labels")
        return False

    # Merge datasets
    print(f"\n[Step 2/4] Merging Tuesday + Friday...")

    merged_benign = []
    merged_attack = []

    # Load Tuesday
    with open("save/processed/cicids2017_tuesday.json", 'r') as f:
        tuesday = json.load(f)
    merged_benign.extend(tuesday['benign'])
    merged_attack.extend(tuesday['attack'])

    # Load Friday
    merged_benign.extend(data['benign'])
    merged_attack.extend(data['attack'])

    merged_data = {'benign': merged_benign, 'attack': merged_attack}

    # Save merged
    merged_path = "save/processed/cicids2017_tuesday_friday_merged.json"
    with open(merged_path, 'w') as f:
        json.dump(merged_data, f)

    print(f"  Merged dataset:")
    print(f"    Total Benign: {len(merged_benign):,}")
    print(f"    Total Attack: {len(merged_attack):,}")
    print(f"    Total Samples: {len(merged_benign) + len(merged_attack):,}")
    print(f"    Ratio: {len(merged_benign)/max(len(merged_attack),1):.2f}:1")

    # Update configs
    print(f"\n[Step 3/4] Training models...")
    print(f"  Stage 1: MAWI pretraining")
    print(f"  Stage 2: Adversarial training")
    print(f"  Stage 3: Calibration")
    print(f"  Estimated time: 30-50 minutes\n")

    # Update config to use merged dataset
    update_config(merged_path)

    # Run training
    stages = [
        ("Stage 1", "train/stage1_pretrain.py", "save/logs/stage1_tf.log"),
        ("Stage 2", "train/stage2_adversarial.py", "save/logs/stage2_tf.log"),
        ("Stage 3", "train/stage3_calibration.py", "save/logs/stage3_tf.log"),
    ]

    for stage_name, script, log_path in stages:
        print(f"  Running {stage_name}...")
        cmd = [sys.executable, script]

        with open(log_path, 'w') as log_file:
            result = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT)

        if result.returncode != 0:
            print(f"  ✗ {stage_name} failed!")
            return False

        print(f"  ✓ {stage_name} complete")

    # Evaluate
    print(f"\n[Step 4/4] Evaluating...")

    cmd = [sys.executable, "eval/evaluate.py"]
    result = subprocess.run(cmd, capture_output=True, text=True)

    # Load and show results
    results_path = "save/results/evaluation_results.json"
    with open(results_path, 'r') as f:
        results = json.load(f)

    print("\n" + "="*70)
    print("FINAL RESULTS (Tuesday + Friday)")
    print("="*70)

    clean = results['clean']
    print(f"\nClean Detection:")
    print(f"  F1: {clean['f1']:.4f}")
    print(f"  Precision: {clean['precision']:.4f}")
    print(f"  Recall: {clean['recall']:.4f}")

    evasion = results['evasion']
    f1_scores = []
    for attack_type in evasion:
        for intensity_key in evasion[attack_type]:
            f1_scores.append(evasion[attack_type][intensity_key]['f1'])

    avg_f1 = sum(f1_scores) / len(f1_scores)

    print(f"\nEvasion Detection (avg):")
    print(f"  F1: {avg_f1:.4f}")
    print(f"  Range: {min(f1_scores):.4f} - {max(f1_scores):.4f}")

    gap = clean['f1'] - avg_f1

    print(f"\nKey Metrics:")
    print(f"  Clean F1: {clean['f1']:.4f}")
    print(f"  Evasion F1: {avg_f1:.4f}")
    print(f"  Gap: {gap:.4f} {'✓ Attack shows effect' if gap > 0.01 else '⚠ Gap small'}")

    print(f"\nvs Wedjat Baseline:")
    print(f"  Wedjat Clean: ~0.92")
    print(f"  Ours Clean: {clean['f1']:.4f} {'✓ Better' if clean['f1'] > 0.92 else '✗ Worse'}")
    print(f"  Wedjat Evasion: ~0.65")
    print(f"  Ours Evasion: {avg_f1:.4f} {'✓ Better' if avg_f1 > 0.65 else '✗ Worse'}")

    print("="*70)

    return True


def update_config(data_path: str):
    """Update configs to use merged dataset."""
    import yaml

    configs = [
        'config/stage2_adversarial.yaml',
        'config/stage3_calibration.yaml',
        'config/eval.yaml',
    ]

    for config_path in configs:
        if not os.path.exists(config_path):
            continue

        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        if 'data' in config and 'cicids_json' in config['data']:
            config['data']['cicids_json'] = data_path

            with open(config_path, 'w') as f:
                yaml.dump(config, f)

            print(f"  Updated {config_path}")


if __name__ == '__main__':
    try:
        success = monitor_and_pipeline()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted")
        sys.exit(1)

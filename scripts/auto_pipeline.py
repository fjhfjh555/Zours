"""
Automated pipeline: Monitor Friday processing and continue when complete.
"""
import os
import sys
import time
import subprocess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def monitor_and_continue():
    """Monitor Friday processing and auto-continue when complete."""

    friday_output = "save/processed/cicids2017_friday_merged.json"
    log_file = "save/logs/friday_processing.log"

    print("="*70)
    print("AUTOMATED PIPELINE")
    print("Monitoring Friday dataset processing...")
    print("="*70 + "\n")

    # Monitor progress
    last_packets = 0
    check_interval = 15  # seconds

    while not os.path.exists(friday_output):
        # Show progress
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                lines = f.readlines()

            for line in reversed(lines[-5:]):
                if 'packets extracted' in line:
                    try:
                        parts = line.split('...')[-1].strip().split()
                        if len(parts) >= 4:
                            packets = int(parts[0].replace(',', ''))
                            if packets > last_packets:
                                progress = packets / 2000000 * 100  # Estimate 2M total
                                print(f"\r[{time.strftime('%H:%M:%S')}] Progress: {packets:,} packets ({progress:.1f}%)    ", end='', flush=True)
                                last_packets = packets
                    except:
                        pass
                    break

        time.sleep(check_interval)

    print(f"\n\n✓ Friday processing complete!")

    # Show summary
    import json
    with open(friday_output, 'r') as f:
        data = json.load(f)

    print(f"\nFriday Dataset Summary:")
    print(f"  Benign: {len(data['benign']):,}")
    print(f"  Attack: {len(data['attack']):,}")
    print(f"  Total: {len(data['benign']) + len(data['attack']):,}")

    # Continue with merge and training
    print(f"\n{'='*70}")
    print("CONTINUING WITH MERGE AND TRAINING")
    print(f"{'='*70}\n")

    # Merge datasets
    print("[Step 1/4] Merging Tuesday + Friday datasets...")
    from scripts.merge_datasets import merge_datasets
    merged_path = merge_datasets()

    if not merged_path:
        print("[ERROR] Failed to merge datasets")
        return False

    # Update configs
    print("[Step 2/4] Updating training configs...")
    from scripts.train_with_friday import update_config
    update_config(merged_path)

    # Train
    print("[Step 3/4] Training models...")
    print("  This will take 30-50 minutes...")
    print("  Stage 1: MAWI pretraining")
    print("  Stage 2: Adversarial training")
    print("  Stage 3: Calibration")

    # Run training stages
    stages = [
        ("Stage 1", "train/stage1_pretrain.py", "save/logs/stage1_friday.log"),
        ("Stage 2", "train/stage2_adversarial.py", "save/logs/stage2_friday.log"),
        ("Stage 3", "train/stage3_calibration.py", "save/logs/stage3_friday.log"),
    ]

    for stage_name, script, log_path in stages:
        print(f"\n  Running {stage_name}...")
        cmd = [sys.executable, script]

        with open(log_path, 'w') as log_file:
            result = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT)

        if result.returncode != 0:
            print(f"  [ERROR] {stage_name} failed!")
            return False

        print(f"  ✓ {stage_name} complete")

    # Evaluate
    print("[Step 4/4] Evaluating models...")
    cmd = [sys.executable, "eval/evaluate.py"]
    result = subprocess.run(cmd, capture_output=True, text=True)

    print(result.stdout)

    # Load and display results
    results_path = "save/results/evaluation_results.json"
    if os.path.exists(results_path):
        with open(results_path, 'r') as f:
            results = json.load(f)

        print("\n" + "="*70)
        print("FINAL RESULTS")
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

        if f1_scores:
            avg_f1 = sum(f1_scores) / len(f1_scores)
            print(f"\nEvasion Detection (avg):")
            print(f"  F1: {avg_f1:.4f}")
            print(f"  Range: {min(f1_scores):.4f} - {max(f1_scores):.4f}")

            gap = clean['f1'] - avg_f1
            print(f"\nKey Metrics:")
            print(f"  Clean F1: {clean['f1']:.4f}")
            print(f"  Evasion F1: {avg_f1:.4f}")
            print(f"  Gap: {gap:.4f} ({'✓ Attack shows effect' if gap > 0.01 else '⚠ Gap too small'})")

            print(f"\nvs Wedjat Baseline:")
            print(f"  Wedjat Clean: ~0.92")
            print(f"  Ours Clean: {clean['f1']:.4f} ({'✓ Better' if clean['f1'] > 0.92 else '✗ Worse'})")
            print(f"  Wedjat Evasion: ~0.65")
            print(f"  Ours Evasion: {avg_f1:.4f} ({'✓ Better' if avg_f1 > 0.65 else '✗ Worse'})")

        print("="*70)

    print("\n✓ PIPELINE COMPLETE!")
    return True


if __name__ == '__main__':
    try:
        success = monitor_and_continue()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user")
        sys.exit(1)

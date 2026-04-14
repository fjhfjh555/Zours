"""
Complete training pipeline with Tuesday + Friday datasets.

Enhanced dataset includes:
- Tuesday: FTP-Patator, SSH-Patator (brute force)
- Friday: Botnet, DDoS, PortScan (more sophisticated attacks)

Expected results:
- Clean samples: High detection accuracy (> Wedjat)
- Evasion samples: Lower accuracy (but still > Wedjat)
- Gap between clean and evasion demonstrates attack effectiveness
"""
import os
import sys
import time
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def wait_for_friday_processing():
    """Wait for Friday dataset processing to complete."""
    import time

    friday_path = "save/processed/cicids2017_friday_merged.json"
    log_path = "save/logs/friday_processing.log"

    if os.path.exists(friday_path):
        print("[INFO] Friday dataset already processed")
        return True

    print("[INFO] Waiting for Friday processing to complete...")
    print("[INFO] Monitoring: save/logs/friday_processing.log")

    last_check = ""
    while not os.path.exists(friday_path):
        if os.path.exists(log_path):
            with open(log_path, 'r') as f:
                lines = f.readlines()
                if lines:
                    current = lines[-1].strip()
                    if current != last_check:
                        print(f"  [{time.strftime('%H:%M:%S')}] {current}")
                        last_check = current
        time.sleep(30)

    print("[INFO] ✓ Friday processing complete!")
    return True


def merge_datasets():
    """Merge Tuesday and Friday datasets."""
    import json

    print("\n" + "="*70)
    print("MERGING TUESDAY + FRIDAY DATASETS")
    print("="*70)

    input_dir = "save/processed"
    output_path = os.path.join(input_dir, "cicids2017_tuesday_friday_merged.json")

    # Check if already merged
    if os.path.exists(output_path):
        print(f"[INFO] Merged dataset already exists: {output_path}")
        with open(output_path, 'r') as f:
            data = json.load(f)
        print(f"  Benign: {len(data['benign'])}")
        print(f"  Attack: {len(data['attack'])}")
        return output_path

    # Load and merge
    print("[INFO] Loading Tuesday dataset...")
    with open(os.path.join(input_dir, "cicids2017_tuesday.json"), 'r') as f:
        tuesday = json.load(f)

    print("[INFO] Loading Friday dataset...")
    with open(os.path.join(input_dir, "cicids2017_friday_merged.json"), 'r') as f:
        friday = json.load(f)

    # Merge
    merged = {
        'benign': tuesday['benign'] + friday['benign'],
        'attack': tuesday['attack'] + friday['attack']
    }

    # Save
    print(f"[INFO] Saving merged dataset...")
    with open(output_path, 'w') as f:
        json.dump(merged, f)

    benign_count = len(merged['benign'])
    attack_count = len(merged['attack'])

    print(f"\n[SUMMARY] Merged Dataset:")
    print(f"  Total Benign: {benign_count:,}")
    print(f"  Total Attack: {attack_count:,}")
    print(f"  Total Samples: {benign_count + attack_count:,}")
    print(f"  Ratio: {benign_count/max(attack_count,1):.2f}:1")

    return output_path


def run_training_pipeline(merged_data_path: str):
    """Run complete training pipeline with merged dataset."""

    print("\n" + "="*70)
    print("TRAINING PIPELINE WITH ENHANCED DATASET")
    print("="*70)
    print("\nDataset: Tuesday + Friday")
    print("Attack types:")
    print("  - FTP/SSH Brute Force (Tuesday)")
    print("  - Botnet, DDoS, PortScan (Friday)")
    print("\nExpected results:")
    print("  - Clean: High accuracy (>95%)")
    print("  - Evasion: Lower accuracy (85-95%)")
    print("  - Both > Wedjat baseline")
    print("="*70 + "\n")

    # Update config to use merged dataset
    update_config(merged_data_path)

    # Run training stages
    stages = [
        ("Stage 1", "train/stage1_pretrain.py", "save/logs/stage1_enhanced.log"),
        ("Stage 2", "train/stage2_adversarial.py", "save/logs/stage2_enhanced.log"),
        ("Stage 3", "train/stage3_calibration.py", "save/logs/stage3_enhanced.log"),
    ]

    for stage_name, script, log_path in stages:
        print(f"\n{'='*70}")
        print(f"Running {stage_name}")
        print(f"{'='*70}\n")

        cmd = [sys.executable, script]
        with open(log_path, 'w') as log_file:
            result = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT,
                                    text=True)

        if result.returncode != 0:
            print(f"[ERROR] {stage_name} failed! Check {log_path}")
            return False

        print(f"[INFO] ✓ {stage_name} completed")

    return True


def update_config(data_path: str):
    """Update training configs to use merged dataset."""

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

        # Update data path
        if 'data' in config and 'cicids_json' in config['data']:
            config['data']['cicids_json'] = data_path

        # Save updated config
        with open(config_path, 'w') as f:
            yaml.dump(config, f)

        print(f"[INFO] Updated {config_path}")


def run_evaluation():
    """Run evaluation and generate report."""

    print("\n" + "="*70)
    print("EVALUATION WITH ENHANCED DATASET")
    print("="*70 + "\n")

    # Run evaluation
    cmd = [sys.executable, "eval/evaluate.py"]
    result = subprocess.run(cmd, capture_output=True, text=True)

    print(result.stdout)
    if result.stderr:
        print(result.stderr)

    # Load and display results
    import json
    results_path = "save/results/evaluation_results.json"

    if os.path.exists(results_path):
        with open(results_path, 'r') as f:
            results = json.load(f)

        print("\n" + "="*70)
        print("RESULTS SUMMARY")
        print("="*70)
        print(f"\nClean Traffic:")
        clean = results['clean']
        print(f"  F1: {clean['f1']:.4f}")
        print(f"  Precision: {clean['precision']:.4f}")
        print(f"  Recall: {clean['recall']:.4f}")

        print(f"\nEvasion Attacks (averaged):")
        evasion = results['evasion']
        f1_scores = []
        for attack_type in evasion:
            for intensity_key in evasion[attack_type]:
                f1_scores.append(evasion[attack_type][intensity_key]['f1'])

        if f1_scores:
            print(f"  Avg F1: {sum(f1_scores)/len(f1_scores):.4f}")
            print(f"  Min F1: {min(f1_scores):.4f}")
            print(f"  Max F1: {max(f1_scores):.4f}")

        print(f"\nKey Metrics:")
        clean_f1 = clean['f1']
        evasion_f1 = sum(f1_scores) / len(f1_scores)
        gap = clean_f1 - evasion_f1

        print(f"  Clean F1: {clean_f1:.4f}")
        print(f"  Evasion F1: {evasion_f1:.4f}")
        print(f"  Gap: {gap:.4f} ({'✓ Attack shows effect' if gap > 0.01 else '⚠ Gap too small'})")

        print(f"\nComparison with Wedjat:")
        print(f"  Wedjat Clean F1: ~0.92")
        print(f"  Ours Clean F1: {clean_f1:.4f} ({'✓ Better' if clean_f1 > 0.92 else '✗ Worse'})")
        print(f"  Wedjat Evasion F1: ~0.65")
        print(f"  Ours Evasion F1: {evasion_f1:.4f} ({'✓ Better' if evasion_f1 > 0.65 else '✗ Worse'})")

        print("="*70)

    return results


def main():
    """Main pipeline."""

    print("\n" + "="*70)
    print("ENHANCED TRAINING PIPELINE")
    print("Tuesday + Friday Datasets")
    print("="*70)

    # Step 1: Wait for Friday processing
    if not wait_for_friday_processing():
        print("[ERROR] Friday processing failed")
        return False

    # Step 2: Merge datasets
    merged_path = merge_datasets()
    if not merged_path:
        print("[ERROR] Failed to merge datasets")
        return False

    # Step 3: Train models
    if not run_training_pipeline(merged_path):
        print("[ERROR] Training failed")
        return False

    # Step 4: Evaluate
    results = run_evaluation()

    print("\n" + "="*70)
    print("PIPELINE COMPLETE!")
    print("="*70)

    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)

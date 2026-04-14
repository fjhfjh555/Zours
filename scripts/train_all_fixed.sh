"""
Complete training pipeline with deduplicated data.

Runs all three stages sequentially:
1. Stage 1: MAWI pretraining
2. Stage 2: Adversarial training
3. Stage 3: Calibration
4. Evaluation with balanced test set
"""
import os
import sys
import time
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.common import setup_logger


def run_stage(stage_name: str, script_path: str, log_path: str):
    """Run a training stage and wait for completion."""
    logger = setup_logger('pipeline', 'save/logs/pipeline')

    logger.info(f"\n{'='*70}")
    logger.info(f"Starting {stage_name}")
    logger.info(f"{'='*70}\n")

    cmd = [sys.executable, script_path]
    log_file = open(log_path, 'w')

    logger.info(f"Command: {' '.join(cmd)}")
    logger.info(f"Log: {log_path}")

    start_time = time.time()
    process = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True)

    # Wait for completion
    process.wait()
    elapsed = time.time() - start_time

    log_file.close()

    if process.returncode == 0:
        logger.info(f"{stage_name} completed successfully in {elapsed/60:.1f} minutes")
        return True
    else:
        logger.error(f"{stage_name} FAILED after {elapsed/60:.1f} minutes")
        logger.error(f"Check log: {log_path}")
        return False


def main():
    """Run complete training pipeline."""
    logger = setup_logger('pipeline', 'save/logs/pipeline')

    logger.info("\n" + "="*70)
    logger.info("COMPLETE TRAINING PIPELINE (DEDUPLICATED DATA)")
    logger.info("="*70)
    logger.info("\nThis pipeline will:")
    logger.info("1. Train Stage 1: MAWI pretraining")
    logger.info("2. Train Stage 2: Adversarial training (NO DATA LEAKAGE)")
    logger.info("3. Train Stage 3: Calibration (NO DATA LEAKAGE)")
    logger.info("4. Evaluate with balanced test set (FAIR EVALUATION)")
    logger.info("\nExpected results:")
    logger.info("- Lower F1 scores (70-90% instead of 99%)")
    logger.info("- More realistic performance estimates")
    logger.info("- No data leakage between train/val/test")
    logger.info("="*70 + "\n")

    base_dir = Path(__file__).parent.parent
    save_dir = base_dir / 'save'

    stages = [
        {
            'name': 'Stage 1: MAWI Pretraining',
            'script': str(base_dir / 'train' / 'stage1_pretrain.py'),
            'log': str(save_dir / 'logs' / 'stage1_train.log'),
            'checkpoint': str(save_dir / 'stage1' / 'stage1_best.pt'),
        },
        {
            'name': 'Stage 2: Adversarial Training',
            'script': str(base_dir / 'train' / 'stage2_adversarial.py'),
            'log': str(save_dir / 'logs' / 'stage2_train.log'),
            'checkpoint': str(save_dir / 'stage2' / 'stage2_best.pt'),
            'depends_on': str(save_dir / 'stage1' / 'stage1_best.pt'),
        },
        {
            'name': 'Stage 3: Calibration',
            'script': str(base_dir / 'train' / 'stage3_calibration.py'),
            'log': str(save_dir / 'logs' / 'stage3_train.log'),
            'checkpoint': str(save_dir / 'stage3' / 'stage3_best.pt'),
            'depends_on': str(save_dir / 'stage2' / 'stage2_best.pt'),
        },
    ]

    # Run stages sequentially
    for i, stage in enumerate(stages, 1):
        # Check dependencies
        if 'depends_on' in stage:
            if not os.path.exists(stage['depends_on']):
                logger.error(f"Dependency not found: {stage['depends_on']}")
                logger.error(f"Please run previous stages first")
                return False

        # Run stage
        success = run_stage(stage['name'], stage['script'], stage['log'])

        if not success:
            logger.error(f"\nPipeline FAILED at {stage['name']}")
            logger.error("Please check the logs and fix the issue")
            return False

        # Verify checkpoint
        if not os.path.exists(stage['checkpoint']):
            logger.error(f"Checkpoint not found: {stage['checkpoint']}")
            return False

        logger.info(f"✓ {stage['name']} completed successfully")

    # All stages completed
    logger.info("\n" + "="*70)
    logger.info("ALL STAGES COMPLETED SUCCESSFULLY!")
    logger.info("="*70)
    logger.info("\nNext steps:")
    logger.info("1. Run evaluation: python eval/evaluate.py")
    logger.info("2. Check results: save/results/evaluation_results.json")
    logger.info("3. Compare with previous results (before deduplication)")
    logger.info("\nExpected changes:")
    logger.info("- F1 scores will be lower (70-90% vs 99%)")
    logger.info("- This is the REAL performance without data leakage")
    logger.info("="*70 + "\n")

    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)

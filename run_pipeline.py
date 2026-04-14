"""
AdvFusion: Complete Pipeline Runner.

Orchestrates the full workflow:
1. Data preprocessing (CIC-IDS2017 PCAP -> JSON)
2. Stage 1: MAWI unsupervised pretraining
3. Stage 2: Adversarial contrastive pretraining
4. Stage 3: Joint calibration
5. Evaluation
6. Visualization

Usage:
    python run_pipeline.py --all              # Run full pipeline
    python run_pipeline.py --preprocess       # Only preprocess data
    python run_pipeline.py --stage1           # Only Stage 1
    python run_pipeline.py --stage2           # Only Stage 2
    python run_pipeline.py --stage3           # Only Stage 3
    python run_pipeline.py --eval             # Only evaluation
    python run_pipeline.py --visualize        # Only visualization
"""
import os
import sys
import argparse
import time

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from utils.common import set_seed, setup_logger, get_device


def run_preprocess(args):
    """Step 0: Convert CIC-IDS2017 PCAP to JSON format."""
    from data.cicids_parser import parse_cicids2017

    logger = setup_logger('preprocess')
    logger.info("=" * 60)
    logger.info("Step 0: Data Preprocessing")
    logger.info("=" * 60)

    pcap_path = args.pcap
    label_path = args.labels
    output_path = args.cicids_json

    if os.path.exists(output_path):
        logger.info(f"Processed data already exists: {output_path}")
        logger.info("Skipping preprocessing. Use --force to override.")
        if not args.force:
            return

    logger.info(f"PCAP: {pcap_path}")
    logger.info(f"Labels: {label_path}")
    logger.info(f"Output: {output_path}")

    parse_cicids2017(
        pcap_path=pcap_path,
        label_csv_path=label_path,
        output_path=output_path,
        segment_len=100,
        max_packets=args.max_packets,
        max_flows=args.max_flows,
        scale=args.scale,
    )


def run_stage1(args):
    """Step 1: MAWI unsupervised pretraining."""
    from train.stage1_pretrain import train_stage1

    logger = setup_logger('pipeline')
    logger.info("\n" + "=" * 60)
    logger.info("Step 1: MAWI Unsupervised Multimodal Pretraining")
    logger.info("=" * 60)

    config_path = os.path.join(PROJECT_ROOT, args.stage1_config)
    model = train_stage1(config_path)
    return model


def run_stage2(args):
    """Step 2: Adversarial contrastive pretraining."""
    from train.stage2_adversarial import train_stage2

    logger = setup_logger('pipeline')
    logger.info("\n" + "=" * 60)
    logger.info("Step 2: Adversarial Contrastive Pretraining (ACP)")
    logger.info("=" * 60)

    config_path = os.path.join(PROJECT_ROOT, args.stage2_config)
    model = train_stage2(config_path)
    return model


def run_stage3(args):
    """Step 3: Joint calibration."""
    from train.stage3_calibration import train_stage3

    logger = setup_logger('pipeline')
    logger.info("\n" + "=" * 60)
    logger.info("Step 3: Joint Calibration")
    logger.info("=" * 60)

    config_path = os.path.join(PROJECT_ROOT, args.stage3_config)
    model = train_stage3(config_path)
    return model


def run_eval(args):
    """Step 4: Evaluation."""
    from eval.evaluate import run_evaluation

    logger = setup_logger('pipeline')
    logger.info("\n" + "=" * 60)
    logger.info("Step 4: Evaluation")
    logger.info("=" * 60)

    config_path = os.path.join(PROJECT_ROOT, args.eval_config)
    results = run_evaluation(config_path)
    return results


def run_visualize(args):
    """Step 5: Visualization."""
    from eval.visualize import plot_training_curves

    logger = setup_logger('pipeline')
    logger.info("\n" + "=" * 60)
    logger.info("Step 5: Visualization")
    logger.info("=" * 60)

    log_dir = os.path.join(PROJECT_ROOT, 'save/logs')
    fig_dir = os.path.join(PROJECT_ROOT, 'save/figures')

    plot_training_curves(log_dir, fig_dir)
    logger.info(f"Figures saved to: {fig_dir}")


def main():
    parser = argparse.ArgumentParser(description='AdvFusion Pipeline')

    # Pipeline control
    parser.add_argument('--all', action='store_true', help='Run full pipeline')
    parser.add_argument('--preprocess', action='store_true', help='Only preprocess data')
    parser.add_argument('--stage1', action='store_true', help='Only Stage 1')
    parser.add_argument('--stage2', action='store_true', help='Only Stage 2')
    parser.add_argument('--stage3', action='store_true', help='Only Stage 3')
    parser.add_argument('--eval', action='store_true', help='Only evaluation')
    parser.add_argument('--visualize', action='store_true', help='Only visualization')

    # Data paths
    parser.add_argument('--pcap', type=str,
                        default='D:/Tuesday-WorkingHours-cicids2017.pcap',
                        help='CIC-IDS2017 PCAP path')
    parser.add_argument('--labels', type=str,
                        default='D:/TrafficLabelling/Tuesday-WorkingHours.pcap_ISCX.csv',
                        help='TrafficLabelling CSV path')
    parser.add_argument('--cicids-json', type=str,
                        default='save/processed/cicids2017_tuesday.json',
                        help='Output JSON path')
    parser.add_argument('--max-packets', type=int, default=None,
                        help='Max packets to read (for testing)')
    parser.add_argument('--max-flows', type=int, default=None,
                        help='Max output flows')
    parser.add_argument('--scale', type=str, default=None,
                        choices=['test', 'small', 'medium', 'large'],
                        help='Data scale preset: test(~1K), small(~10K), medium(~50K), large(~200K)')
    parser.add_argument('--force', action='store_true',
                        help='Force re-preprocess even if output exists')

    # Config paths
    parser.add_argument('--stage1-config', type=str, default='config/stage1_pretrain.yaml')
    parser.add_argument('--stage2-config', type=str, default='config/stage2_adversarial.yaml')
    parser.add_argument('--stage3-config', type=str, default='config/stage3_calibration.yaml')
    parser.add_argument('--eval-config', type=str, default='config/eval.yaml')

    args = parser.parse_args()

    # If no specific step selected, run all
    if not any([args.preprocess, args.stage1, args.stage2, args.stage3,
                args.eval, args.visualize]):
        args.all = True

    set_seed(42)
    start_time = time.time()

    if args.all or args.preprocess:
        run_preprocess(args)

    if args.all or args.stage1:
        run_stage1(args)

    if args.all or args.stage2:
        run_stage2(args)

    if args.all or args.stage3:
        run_stage3(args)

    if args.all or args.eval:
        run_eval(args)

    if args.all or args.visualize:
        run_visualize(args)

    elapsed = time.time() - start_time
    print(f"\nPipeline completed in {elapsed / 60:.1f} minutes.")


if __name__ == '__main__':
    main()

"""
Monitor training progress for Stage 1 and Stage 2.
"""
import os
import time
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def monitor_training():
    """Monitor training progress."""

    print("\n" + "="*70)
    print("训练进度监控")
    print("="*70)
    print("\n监控 Stage 1 和 Stage 2 训练...")
    print("按 Ctrl+C 停止监控\n")

    stage1_log = "save/logs/stage1_combined.log"
    stage2_log = "save/logs/stage2_combined.log"

    try:
        epoch1 = 0
        epoch2 = 0

        while True:
            # Check Stage 1
            if os.path.exists(stage1_log):
                with open(stage1_log, 'r') as f:
                    lines = f.readlines()

                for line in reversed(lines):
                    if 'Epoch ' in line and '/15' in line:
                        try:
                            parts = line.split('Epoch ')[1].split('/')[0].strip()
                            current_epoch = int(parts)
                            if current_epoch != epoch1:
                                epoch1 = current_epoch
                                print(f"[Stage 1] Epoch {epoch1}/15")
                        except:
                            pass
                        break

            # Check Stage 2
            if os.path.exists(stage2_log):
                with open(stage2_log, 'r') as f:
                    lines = f.readlines()

                for line in reversed(lines):
                    if 'Epoch ' in line and '/40' in line:
                        try:
                            parts = line.split('Epoch ')[1].split('/')[0].strip()
                            current_epoch = int(parts)
                            if current_epoch != epoch2:
                                epoch2 = current_epoch
                                print(f"[Stage 2] Epoch {epoch2}/40")
                        except:
                            pass
                        break

            time.sleep(15)

    except KeyboardInterrupt:
        print(f"\n\n监控停止")
        print(f"训练仍在后台继续...")
        print(f"\n当前状态:")
        print(f"  Stage 1: Epoch {epoch1}/15")
        print(f"  Stage 2: Epoch {epoch2}/40")


if __name__ == '__main__':
    monitor_training()

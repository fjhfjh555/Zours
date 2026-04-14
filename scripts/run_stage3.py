"""
Run Stage 3 calibration training with merged dataset.
"""
import sys
import subprocess
from pathlib import Path

# Change to Zours directory
zours_dir = Path(__file__).parent.parent
import os
os.chdir(zours_dir)

print("\n" + "="*70)
print("Stage 3: 校准训练 (Tuesday + Friday)")
print("="*70)

# Run Stage 3
script = "train/stage3_calibration.py"
log_path = "save/logs/stage3_merged.log"

print(f"\n运行 {script}...")
print(f"日志: {log_path}")

cmd = ["conda", "run", "-n", "py310_env", "python", script]

with open(log_path, 'w') as log_file:
    result = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT, shell=True)

if result.returncode != 0:
    print(f"[ERROR] Stage 3 失败!")
    print(f"查看日志: {log_path}")
    sys.exit(1)

print(f"[OK] Stage 3 完成")
sys.exit(0)

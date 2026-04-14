"""
Run complete ablation study: Train without evasion attacks and compare.
"""
import os
import sys
import json
import subprocess
from pathlib import Path

# Change to Zours directory
zours_dir = Path(__file__).parent.parent
os.chdir(zours_dir)

print("\n" + "="*70)
print("消融实验: 对比有/无规避攻击训练")
print("="*70)

print("\n实验设计:")
print("  对照组: 使用规避攻击训练 (已完成)")
print("  实验组: 不使用规避攻击训练")
print("  对比指标: Clean F1, Evasion F1, 差距")

# Step 1: Modify configs
print("\n[Step 1/6] 修改配置（禁用规避攻击）...")
result = subprocess.run(
    ["python", "scripts/ablation_no_evasion.py"],
    capture_output=True,
    text=True
)

if result.returncode != 0:
    print(f"[ERROR] 配置修改失败!")
    print(result.stderr)
    sys.exit(1)

print("  配置修改完成")

# Step 2: Train Stage 2 without evasion
print("\n[Step 2/6] 训练Stage 2（无规避攻击）...")
print("  预计时间: 15-20分钟")

cmd = ["conda", "run", "-n", "py310_env", "python", "train/stage2_adversarial.py"]
with open("save/logs/stage2_no_evasion.log", 'w') as log_file:
    result = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT)

if result.returncode != 0:
    print(f"  [ERROR] Stage 2 训练失败!")
    print(f"  查看日志: save/logs/stage2_no_evasion.log")
    sys.exit(1)

print("  Stage 2 完成")

# Step 3: Train Stage 3 without evasion
print("\n[Step 3/6] 训练Stage 3（无规避攻击）...")
print("  预计时间: 15-20分钟")

cmd = ["conda", "run", "-n", "py310_env", "python", "train/stage3_calibration.py"]
with open("save/logs/stage3_no_evasion.log", 'w') as log_file:
    result = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT)

if result.returncode != 0:
    print(f"  [ERROR] Stage 3 训练失败!")
    print(f"  查看日志: save/logs/stage3_no_evasion.log")
    sys.exit(1)

print("  Stage 3 完成")

# Step 4: Evaluate without evasion training
print("\n[Step 4/6] 评估模型（无规避攻击训练）...")

cmd = ["conda", "run", "-n", "py310_env", "python", "eval/evaluate.py"]
with open("save/logs/eval_no_evasion.log", 'w') as log_file:
    result = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT)

if result.returncode != 0:
    print(f"  [ERROR] 评估失败!")
    print(f"  查看日志: save/logs/eval_no_evasion.log")
    sys.exit(1)

# Load results
with open("save/results/evaluation_results.json", 'r') as f:
    no_evasion_results = json.load(f)

# Save no-evasion results
with open("save/results/ablation_no_evasion.json", 'w') as f:
    json.dump(no_evasion_results, f, indent=2)

print("  评估完成")

# Step 5: Restore configs
print("\n[Step 5/6] 恢复原始配置...")
result = subprocess.run(
    ["python", "scripts/ablation_no_evasion.py", "--restore"],
    capture_output=True,
    text=True
)

if result.returncode != 0:
    print(f"[WARNING] 配置恢复失败，请手动恢复")

print("  配置已恢复")

# Step 6: Compare results
print("\n[Step 6/6] 对比结果...")

# Load with-evasion results (original)
with open("save/results/ablation_with_evasion.json", 'r') as f:
    with_evasion_results = json.load(f)

# Calculate metrics
def calculate_metrics(results):
    clean = results['clean']
    evasion = results['evasion']

    f1_scores = []
    for attack in evasion:
        for intensity in evasion[attack]:
            f1_scores.append(evasion[attack][intensity]['f1'])

    avg_evasion_f1 = sum(f1_scores) / len(f1_scores)
    gap = clean['f1'] - avg_evasion_f1

    return {
        'clean_f1': clean['f1'],
        'evasion_f1': avg_evasion_f1,
        'gap': gap
    }

with_evasion = calculate_metrics(with_evasion_results)
no_evasion = calculate_metrics(no_evasion_results)

print("\n" + "="*70)
print("消融实验结果对比")
print("="*70)

print(f"\n【使用规避攻击训练】(对照组):")
print(f"  Clean F1:      {with_evasion['clean_f1']*100:.2f}%")
print(f"  Evasion F1:    {with_evasion['evasion_f1']*100:.2f}%")
print(f"  差距:          {with_evasion['gap']*100:+.2f}%")

print(f"\n【不使用规避攻击训练】(实验组):")
print(f"  Clean F1:      {no_evasion['clean_f1']*100:.2f}%")
print(f"  Evasion F1:    {no_evasion['evasion_f1']*100:.2f}%")
print(f"  差距:          {no_evasion['gap']*100:+.2f}%")

print(f"\n【差异分析】:")
clean_diff = no_evasion['clean_f1'] - with_evasion['clean_f1']
evasion_diff = no_evasion['evasion_f1'] - with_evasion['evasion_f1']

print(f"  Clean F1变化:  {clean_diff*100:+.2f}%")
print(f"  Evasion F1变化: {evasion_diff*100:+.2f}%")

print(f"\n【结论】:")
if abs(evasion_diff) < 0.01:
    print("  *** 规避攻击训练对Evasion检测无显��影响 ***")
    print("  可能原因:")
    print("    1. 规避攻击方法本身有问题（过于简单）")
    print("    2. 模型已经足够鲁棒，无需对抗训练")
    print("    3. 测试集的规避攻击与训练集相似（数据泄露）")
elif evasion_diff > 0:
    print("  *** 不使用规避攻击训练反而更好！***")
    print("  说明: 规避攻击训练可能引入了噪声")
elif evasion_diff < -0.01:
    print("  *** 规避攻击训练有效提升了鲁棒性！***")
    print("  说明: 当前规避攻击方法是有效的")

print("="*70)

# Save comparison
comparison = {
    'with_evasion': with_evasion,
    'no_evasion': no_evasion,
    'differences': {
        'clean_f1': clean_diff,
        'evasion_f1': evasion_diff
    }
}

with open("save/results/ablation_comparison.json", 'w') as f:
    json.dump(comparison, f, indent=2)

print(f"\n结果已保存到: save/results/ablation_comparison.json")
print("\n实验完成！")

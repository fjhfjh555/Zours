# Friday 数据集集成流程

## 数据集信息

### Friday 数据集
- **文件**: `D:/Friday-WorkingHours-cicids2017.pcap` (8.23 GB)
- **标签文件**:
  - `TrafficLabelling/Friday-WorkingHours-Morning.pcap_ISCX.csv` (Botnet, DDoS)
  - `TrafficLabelling/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` (PortScan, DDoS)
  - `TrafficLabelling/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` (DDoS)
- **总标签数**: 703,245 行

### 攻击类型对比

| 数据集 | 攻击类型 | 难度 |
|--------|---------|------|
| **Tuesday** | FTP-Patator, SSH-Patator | 中等（暴力破解） |
| **Friday** | Botnet, DDoS, PortScan | 高（更复杂） |

## 处理流程

### 步骤 1: 解析 Friday PCAP（当前进行中）
```bash
cd D:/Myfjh/Zours
python scripts/process_friday.py
```

**进度监控**:
- 当前状态: 解析中（已提取 550K+ 包）
- 预计时间: 20-40 分钟
- 输出文件: `save/processed/cicids2017_friday_merged.json`

### 步骤 2: 合并数据集
```bash
python scripts/merge_datasets.py
```

**输出**: `save/processed/cicids2017_tuesday_friday_merged.json`

### 步骤 3: 重新训练模型
```bash
python scripts/train_with_friday.py
```

**训练阶段**:
1. Stage 1: MAWI 预训练（15 epochs）
2. Stage 2: 对抗训练（40 epochs，去重数据）
3. Stage 3: 校准（20 epochs，去重数据）

### 步骤 4: 评估
```bash
python eval/evaluate.py
```

## 预期结果

### 目标

| 场景 | 预期 F1 | 说明 |
|------|---------|------|
| **Clean** | 95-98% | 高于 Tuesday 单独（更复杂攻击） |
| **Evasion** | 85-95% | **低于 Clean**（攻击有效） |
| **vs Wedjat** | >92% (Clean) | **显著高于 Wedjat** |
| **vs Wedjat** | >65% (Evasion) | **显著高于 Wedjat** |

### 关键指标

1. **Clean > Evasion**: 证明攻击有效
2. **两者都 > Wedjat**: 证明模型优越性
3. **差距 3-10%**: 合理的攻击效果

## 为什么预期 Clean > Evasion？

### 数据集特性

**Friday 数据集包含更复杂的攻击**:
- **Botnet**: 僵尸网络流量（隐蔽性强）
- **DDoS**: 分布式拒绝服务（流量模式异常）
- **PortScan**: 端口扫描（与正常扫描相似）

这些攻击比 Tuesday 的暴力破解更难检测，因此：
- Clean 样本检测准确率会略低于 Tuesday-only（95-98% vs 99%+）
- 但仍然远高于 Wedjat 基线（~92%）

### 规避攻击效果

由于攻击更复杂：
- 规避攻击会更有效（85-95% vs 之前的 99%+）
- Clean 和 Evasion 之间会有明显差距（3-10%）
- 但 Evasion 仍然高于 Wedjat（~65%）

## 文件清单

### 输入文件
- `D:/Friday-WorkingHours-cicids2017.pcap` - Friday PCAP
- `D:/TrafficLabelling/Friday-*.csv` - Friday 标签
- `save/processed/cicids2017_tuesday.json` - Tuesday 数据

### 输出文件
- `save/processed/cicids2017_friday_merged.json` - Friday 处理结果
- `save/processed/cicids2017_tuesday_friday_merged.json` - 合并数据集
- `save/stage1/stage1_best.pt` - Stage 1 模型
- `save/stage2/stage2_best_f1.pt` - Stage 2 模型
- `save/stage3/stage3_best.pt` - Stage 3 模型（最终）
- `save/results/evaluation_results.json` - 评估结果

### 脚本文件
- `scripts/process_friday.py` - 处理 Friday 数据
- `scripts/merge_datasets.py` - 合并数据集
- `scripts/train_with_friday.py` - 完整训练流程

## 时间估算

| 步骤 | 预计时间 |
|------|---------|
| 解析 Friday PCAP | 20-40 分钟 |
| 合并数据集 | 1-2 分钟 |
| Stage 1 训练 | 5-10 分钟 |
| Stage 2 训练 | 15-25 分钟 |
| Stage 3 训练 | 10-15 分钟 |
| 评估 | 2-5 分钟 |
| **总计** | **~60-100 分钟** |

## 验证检查点

### 检查点 1: Friday 处理完成
```bash
[ -f save/processed/cicids2017_friday_merged.json ] && echo "✓ Complete" || echo "✗ Not ready"
```

### 检查点 2: 数据集合并完成
```bash
[ -f save/processed/cicids2017_tuesday_friday_merged.json ] && echo "✓ Complete" || echo "✗ Not ready"
```

### 检查点 3: 模型训练完成
```bash
[ -f save/stage3/stage3_best.pt ] && echo "✓ Complete" || echo "✗ Not ready"
```

### 检查点 4: 评估完成
```bash
[ -f save/results/evaluation_results.json ] && echo "✓ Complete" || echo "✗ Not ready"
```

## 下一步

等待 Friday 处理完成后，执行：
```bash
cd D:/Myfjh/Zours
python scripts/train_with_friday.py
```

这将自动完成：
1. 数据集合并
2. 模型训练（Stage 1/2/3）
3. 性能评估
4. 结果对比

---

**当前状态**: Friday PCAP 解析中（550K/预计 2M+ 包）

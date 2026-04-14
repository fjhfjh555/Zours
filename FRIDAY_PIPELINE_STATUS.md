# Friday + Tuesday 完整处理流程

## ✅ 已启动：完整处理流程

### 当前状态

**正在进行**：Friday PCAP 完整解析
- 文件大小：8.23 GB
- 已提取：~45 万包（刚开始）
- 预计总数：~1100 万包
- 预计时间：40-60 分钟

### 🎯 完整流程

```
步骤 1: Friday PCAP 解析 ⏳ (40-60 分钟)
  ↓
步骤 2: 数据集合并 ⏳ (1-2 分钟)
  - Tuesday (147,027 正常 + 6,957 攻击)
  - Friday (预计 100K+ 正常 + 50K+ 攻击)
  ↓
步骤 3: 模型训练 ⏳ (30-50 分钟)
  - Stage 1: MAWI 预训练
  - Stage 2: 对抗训练（去重数据）
  - Stage 3: 校准训练（去重数据）
  ↓
步骤 4: 性能评估 ⏳ (2-5 分钟)
  - Clean 检测
  - 5 种规避攻击 × 3 种强度
  ↓
完成！✓ (总计 80-120 分钟)
```

## 📊 预期最终结果

### 数据集对比

| 指标 | Tuesday only | Tuesday + Friday |
|------|-------------|------------------|
| **正常样本** | 147,027 | ~250,000 |
| **攻击样本** | 6,957 | ~60,000 |
| **攻击类型** | 2 (FTP/SSH 暴力破解) | 5+ (增加 Botnet, DDoS, PortScan) |
| **攻击复杂度** | 中等 | **高** |

### 性能预期

| 场景 | Tuesday | Tuesday+Friday | vs Wedjat |
|------|---------|----------------|-----------|
| **Clean F1** | 99.89% | **95-98%** | >92% ✓ |
| **Evasion F1** | 99.68% | **85-95%** | >65% ✓ |
| **差距** | 0.21% | **3-10%** | ✓ 攻击有效 |

### 为什么会有差距？

**Friday 数据集特性**：
1. **Botnet** - 僵尸网络（隐蔽性强）
2. **DDoS** - 分布式拒绝服务（异常模式）
3. **PortScan** - 端口扫描（类似正常流量）

**影响**：
- ✅ Clean 检测更难 → F1 从 99% 降至 95-98%
- ✅ 规避攻击更有效 → Evasion F1 降至 85-95%
- ✅ 明显差距（3-10%）→ 证明攻击有效
- ✅ **两者都远高于 Wedjat** → 证明模型优越性

## 🔍 监控命令

### 实时监控处理进度

```bash
# 方式 1: 自动监控脚本（推荐）
python scripts/monitor_friday.py

# 方式 2: 查看日志
tail -f save/logs/friday_complete.log

# 方式 3: 检查完成状态
ls -lh save/processed/cicids2017_friday_merged.json
```

### 检查点

```bash
# 检查点 1: Friday 处理完成
[ -f save/processed/cicids2017_friday_merged.json ] && echo "✓" || echo "⏳"

# 检查点 2: 数据集合并完成
[ -f save/processed/cicids2017_tuesday_friday_merged.json ] && echo "✓" || echo "⏳"

# 检查点 3: 训练完成
[ -f save/stage3/stage3_best.pt ] && echo "✓" || echo "⏳"

# 检查点 4: 评估完成
[ -f save/results/evaluation_results.json ] && echo "✓" || echo "⏳"
```

## ⏱️ 时间估算

| 步骤 | 预计时间 | 状态 |
|------|---------|------|
| Friday PCAP 解析 | 40-60 分钟 | ⏳ 进行中 |
| 数据集合并 | 1-2 分钟 | ⏳ 等待 |
| Stage 1 训练 | 5-10 分钟 | ⏳ 等待 |
| Stage 2 训练 | 15-25 分钟 | ⏳ 等待 |
| Stage 3 训练 | 10-15 分钟 | ⏳ 等待 |
| 性能评估 | 2-5 分钟 | ⏳ 等待 |
| **总计** | **80-120 分钟** | - |

## 🎯 成功标准

### 必须达成

1. ✅ **Clean F1 > Wedjat (92%)**
   - 预期：95-98%
   
2. ✅ **Evasion F1 > Wedjat (65%)**
   - 预期：85-95%
   
3. ✅ **Clean F1 > Evasion F1**（攻击有效）
   - 预期差距：3-10%

### 关键验证

完成后的验证清单：

- [ ] Friday 处理完成（包含攻击样本）
- [ ] 数据集成功合并
- [ ] 模型训练完成（3 个阶段）
- [ ] 评估完成
- [ ] Clean F1 > 92% (Wedjat)
- [ ] Evasion F1 > 65% (Wedjat)
- [ ] Clean F1 > Evasion F1（差距 > 1%）
- [ ] 结果优于 Tuesday-only

## 📝 关键文件

### 输入
- `D:/Friday-WorkingHours-cicids2017.pcap` (8.23GB)
- `save/processed/friday_merged_labels.csv`
- `save/processed/cicids2017_tuesday.json`

### 输出
- `save/processed/cicids2017_friday_merged.json`
- `save/processed/cicids2017_tuesday_friday_merged.json`
- `save/stage1/stage1_best.pt`
- `save/stage2/stage2_best_f1.pt`
- `save/stage3/stage3_best.pt`
- `save/results/evaluation_results.json`

## 🚀 自动化

完成后将自动执行所有后续步骤：
1. ✓ 合并数据集
2. ✓ 训练模型
3. ✓ 评估性能
4. ✓ 生成报告

**你只需要等待！** 🎉

---

**当前时间**：约 22:40  
**预计完成**：约 00:00-00:40（80-120 分钟后）

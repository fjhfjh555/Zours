# AdvFusion: 对抗对比多模态融合的鲁棒恶意流量检测框架

## 实验设计方案 v1.0

---

## 一、研究定位与创新点

### 1.1 三源融合定位

| 来源 | 提供什么 | 不提供什么 |
|------|---------|-----------|
| **Wedjat** | 任务定��(抗规避检测)、5种规避攻击、评测指标(F1/P/R)、对比基线 | 深度学习模型、多模态表征、预训练能力 |
| **tFusion** | 多模态架构(Packet/Flow/Host)、融合机制、MAWI预训练范式、数据格式 | 规避攻击处理、对抗鲁棒性、对比预训练策略 |
| **本文创新** | 对抗对比预训练(Adversarial Contrastive Pretraining) | — |

### 1.2 核心创新：对抗对比预训练 (ACP)

**核心思想**：在表示空间中，让模型学会"同一恶意行为即使经过规避扰动，攻击语义仍保持一致"。

具体实现：
- **Anchor**：clean malicious 样本的表示 z_c
- **Positive**：同一 malicious 样本经规避攻击后的表示 z_e
- **Negative**：benign 样本的表示 z_b
- **目标**：sim(z_c, z_e) >> sim(z_c, z_b)，即规避不改变攻击语义的表示位置

**与现有方法的区别**：
- tFusion 的对比学习基于 IP 共现(同IP=正例)，无规避攻击概念
- Wedjat 无显式表示学习，仅靠 BN 结构隐式处理规避
- 本文 ACP 显式地将规避鲁棒性注入表示空间

---

## 二、整体架构设计

### 2.1 框架概览

```
┌─────────────────────────────────────────────────────────────────┐
│                    AdvFusion Framework                          │
│                                                                 │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐             │
│  │  Packet      │  │   Flow      │  │   Host      │  三模态输入  │
│  │  Encoder     │  │   Encoder   │  │   Encoder   │             │
│  │  (Transformer)│  │  (MLP)     │  │  (MLP)      │             │
│  └──────┬───────┘  └──────┬──────┘  └──────┬──────┘             │
│         │                 │                │                     │
│         └─────────────────┼────────────────┘                     │
│                           ▼                                      │
│              ┌────────────────────────┐                          │
│              │  Cross-Modal Attention │  改进的跨模态注意力融合    │
│              │  Fusion Module         │  (真正的多头交叉注意力)     │
│              └───────────┬────────────┘                          │
│                          ▼                                       │
│               ┌──────────────────┐                               │
│               │  Fusion Output   │  [B, d_model=128]             │
│               └────────┬─────────┘                               │
│                        │                                         │
│          ┌─────────────┼─────────────┐                           │
│          ▼             ▼             ▼                            │
│   ┌────────────┐ ┌───────────┐ ┌──────────────┐                 │
│   │ Projection │ │Detection  │ │ Evasion      │  三头输出        │
│   │ Head(128)  │ │ Head(2)   │ │ Discriminator│                 │
│   │(对比预训练) │ │(分类)      │ │(对抗判别)     │                 │
│   └────────────┘ └───────────┘ └──────────────┘                 │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 模型参数配置

| 参数 | tFusion原始值 | AdvFusion值 | 变更原因 |
|------|-------------|------------|---------|
| d_model (hidden dim) | 100 | 128 | 更强的表征能力 |
| n_layers (Transformer) | 1 | 2 | 更深的packet编码 |
| attn_heads | 1 | 4 | 多头捕获不同模式 |
| FFN dim | 400 | 512 | 匹配d_model*4 |
| segment_len | 100 | 100 | 保持一致 |
| seq_feature_dim | 2 | 2 | [info_code, time_pos] |
| nonseq_feature_dim | 6 | 6 | 流级统计特征 |
| interact_feature_dim | 12 | 12 | 交互特征 |
| projection_dim | 128 | 128 | 对比学习投影空间 |
| dropout | 0.1 | 0.1 | 保持一致 |

### 2.3 模态编码器设计

#### Packet Encoder (增强版)
```
输入: x_seq [B, 100, 2]  →  100个包，每个包 [info_code, time_pos]

步骤:
1. Token Embedding:  nn.Embedding(4500, 128) → [B, 100, 128]
2. Positional Encoding: sinusoidal lookup → [B, 100, 128]
3. Embedding = Token + Position → [B, 100, 128]
4. Transformer Block x2:
   - MultiHeadAttention(4 heads, d_k=32)
   - LayerNorm + Residual
   - FFN(128→512→128, GELU)
   - LayerNorm + Residual
5. CLS Token提取: x_seq[:, 0] → [B, 128]

输出: [B, 128]
```

#### Flow Encoder
```
输入: x_non_seq [B, 6]  →  6维流级统计特征

步骤:
1. Linear(6, 128) → ReLU → Linear(128, 128)

输出: [B, 128]
```

#### Host Encoder
```
输入: x_interact [B, 12]  →  12维交互特征

步骤:
1. Linear(12, 128) → ReLU → Linear(128, 128)

输出: [B, 128]
```

### 2.4 跨模态融合模块 (关键改进)

tFusion使用Hadamard积(逐元素相乘)做融合，信息交互能力有限。
AdvFusion改为**真正的多头交叉注意力**：

```python
class CrossModalFusion(nn.Module):
    """
    Q: Host表征 (query - "我在找什么上下文")
    K: Flow表征 (key - "有哪些统计模式")
    V: Packet表征 (value - "原始时序信息的精华")
    """
    def __init__(self, d_model=128, n_heads=4):
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)
        self.gate = nn.Sequential(nn.Linear(d_model*2, d_model), nn.Sigmoid())

    def forward(self, z_pkt, z_flow, z_host):
        Q = self.W_Q(z_host)           # [B, 128]
        K = self.W_K(z_flow)           # [B, 128]
        V = self.W_V(z_pkt)            # [B, 128]

        # 标准交叉注意力 (扩展维度实现多头)
        # Q: [B, 1, d], K: [B, 1, d], V: [B, 1, d]
        # score = softmax(Q @ K^T / sqrt(d_k))  → [B, 1, 1]
        # attn = score @ V                       → [B, 1, d]

        attn_output = scaled_dot_product_attention(Q, K, V)
        attn_output = self.W_O(attn_output)

        # 门控残差连接
        g = self.gate(torch.cat([z_host, attn_output], dim=-1))
        output = g * attn_output + (1 - g) * z_host

        return output  # [B, 128]
```

### 2.5 输出头设计

| 头 | 结构 | 用途 |
|----|------|------|
| Projection Head | Linear(128,128) → ReLU → Linear(128,128) | Stage 1&2 对比学习投影 |
| Detection Head | Linear(128,64) → ReLU → Linear(64,2) | Stage 3 分类任务 |
| Evasion Discriminator | Linear(128,64) → ReLU → Linear(64,5) | Stage 2 判别规避攻击类型 |

---

## 三、数据处理流水线

### 3.1 统一数据格式

所有数据统一为tFusion JSON格式：

```json
{
  "benign": [
    {
      "seq_feature": [[info_code, time_pos], ...],  // 变长，截断/填充到100
      "nonseq_feature": [f1, f2, f3, f4, f5, f6],    // 6维流级特征
      "interact_feature": [i1, ..., i12],             // 12维交互特征
      "len": 87,                                       // 原始流长度
      "id": [src_ip_num, dst_ip_num],                 // IP对
      "label": 0
    }
  ],
  "attack": [
    // 同结构, label=1
  ]
}
```

### 3.2 数据来源与处理

#### (1) MAWI数据 (Stage 1 预训练)
- **位置**: `tfusion/data/mawi/20230101_F.json`, `20200101_G.json`
- **格式**: 已是tFusion JSON，直接使用
- **用途**: 无标签预训练，学习通用流量表征
- **规模**: 2个JSON文件，约635MB

#### (2) CIC-IDS2017数据 (Stage 2&3 训练+评测)
- **位置**: `D:/Tuesday-WorkingHours-cicids2017.pcap` (10.3 GB)
- **标签来源**: `D:/TrafficLabelling/` 目录下的CSV标签文件
- **处理流程**:
  1. 用 dpkt/scapy 解析PCAP
  2. 按5元组(src_ip, dst_ip, src_port, dst_port, protocol)分流
  3. 匹配CSV标签(按时间戳+IP对)
  4. 提取三种模态特征 → 转为tFusion JSON格式
  5. 划分 train/val/test (6:2:2)

**CIC-IDS2017 Tuesday攻击类型**: FTP-Patator, SSH-Patator (Brute Force)

#### (3) Wedjat数据集 (补充测试)
- **位置**: `wedjat/datasets/118/` (2400个PCAP/CAP文件)
- **处理**: 同样解析为tFusion JSON格式
- **用途**: 补充测试集，验证跨数据集泛化性

### 3.3 特征提取规格

#### seq_feature (包级时序特征) - 每包2维
```
info_code: 包长度 * 3 + 方向(0/1/2)  → 编码到 [0, 4499]
time_pos:  min(包间时差 * 1000, 999) → 编码到 [0, 999]
```

#### nonseq_feature (流级统计特征) - 6维
```
[f1] 平均包长
[f2] 包长标准差
[f3] 平均包间时差
[f4] 流持续时间
[f5] 前10包总字节数
[f6] 方向反转次数
```

#### interact_feature (交互级特征) - 12维
```
[i1]  源→目的包数       [i7]  源→目的总字节
[i2]  目的→源包数       [i8]  目的→源总字节
[i3]  源→目的平均包长   [i9]  源→目的平均IPT
[i4]  目的→源平均包长   [i10] 目的→源平均IPT
[i5]  双向包数比        [i11] 流持续时间
[i6]  双向字节比        [i12] 唯一端口数
```

---

## 四、三阶段训练方案

### 4.1 Stage 1: MAWI 无标签多模态预训练

**目标**: 学会通用的多模态流量表征

**数据**: MAWI JSON (仅benign部分)

**预训练任务** (多任务联合):

| 任务 | 损失函数 | 权重 | 目的 |
|------|---------|------|------|
| Masked Packet Prediction (MPP) | CrossEntropy | 0.4 | 学习包序列的上下文关系 |
| Cross-Modal Prediction (CMP) | MSELoss | 0.3 | 学习模态间的关联 |
| IP-Contrastive Learning (IPC) | InfoNCE | 0.3 | 学习流量结构相似性 |

#### 任务1: Masked Packet Prediction (MPP)
- 随机mask 15%的包token
- 用上下文预测被mask的token
- 类似BERT的MLM任务

#### 任务2: Cross-Modal Prediction (CMP)
- 给定packet编码，预测flow统计特征
- 给定flow编码，预测packet CLS token
- 强制模态间信息对齐

#### 任务3: IP-Contrastive Learning (IPC)
- 沿用tFusion的IP共现对比学习
- 同IP对的流为正例，不同IP对为负例

**总损失**:
```
L_stage1 = 0.4 * L_MPP + 0.3 * L_CMP + 0.3 * L_IPC
```

**训练配置**:
- Optimizer: AdamW, lr=1e-3, weight_decay=1e-4
- Scheduler: CosineAnnealingLR
- Epochs: 10-20
- Batch size: 64
- GPU: 单卡

**保存**: Stage1 预训练好的 backbone 权重

### 4.2 Stage 2: 对抗对比预训练 (核心创新)

**目标**: 将规避鲁棒性注入表示空间

**数据**: CIC-IDS2017 有标签数据 + 在线生成的规避样本

#### 规避攻击生成 (5种)

| 攻击类型 | 实现方式 | 影响特征 |
|----------|---------|---------|
| **Padding Attack** | 随机修改包长度(±10%~50%) | seq_feature[info_code], nonseq_feature |
| **Timing Attack** | 在包间时差中添加随机延迟 | seq_feature[time_pos], nonseq_feature |
| **Splitting Attack** | 将大包拆分为多个小包 | seq_feature(包数增加), nonseq_feature |
| **Chaff Injection** | 在流中插入随机噪声包 | seq_feature(序列变化), interact_feature |
| **Adversarial PGD** | 在特征空间用PGD生成对抗扰动 | 所有特征 |

**规避攻击实现细节**:

```python
# 1. Padding Attack
def padding_attack(seq_feature, ratio=0.3):
    """随机修改包长度，模拟填充攻击"""
    for i in range(len(seq_feature)):
        if random.random() < ratio:
            delta = random.uniform(-0.3, 0.3)
            seq_feature[i][0] = clip(seq_feature[i][0] * (1 + delta), 0, 4499)

# 2. Timing Attack
def timing_attack(seq_feature, ratio=0.3):
    """随机修改包间时差，模拟时序混淆"""
    for i in range(1, len(seq_feature)):
        if random.random() < ratio:
            delta = random.uniform(-0.5, 0.5)
            seq_feature[i][1] = clip(seq_feature[i][1] * (1 + delta), 0, 999)

# 3. Splitting Attack
def splitting_attack(seq_feature, threshold=500):
    """将大包拆分为小包，模拟包分片"""
    new_seq = []
    for pkt in seq_feature:
        if pkt[0] > threshold:
            n_split = random.randint(2, 4)
            split_len = pkt[0] // n_split
            split_time = pkt[1] / n_split
            for j in range(n_split):
                new_seq.append([split_len + random.randint(-5, 5), split_time])
        else:
            new_seq.append(pkt)
    return truncate_or_pad(new_seq, max_len=100)

# 4. Chaff Injection
def chaff_injection(seq_feature, inject_ratio=0.15):
    """在流中插入噪声包"""
    n_inject = int(len(seq_feature) * inject_ratio)
    for _ in range(n_inject):
        pos = random.randint(0, len(seq_feature) - 1)
        fake_pkt = [random.randint(40, 400), random.randint(0, 200)]
        seq_feature.insert(pos, fake_pkt)
    return truncate_or_pad(seq_feature, max_len=100)

# 5. Feature-level PGD
def pgd_attack(model, x_seq, x_nonseq, x_interact, y, epsilon=0.1, alpha=0.02, steps=5):
    """在特征空间用PGD生成对抗样本"""
    delta = torch.zeros_like(x_seq, requires_grad=True)
    for _ in range(steps):
        z = model(x_seq + delta, x_nonseq, x_interact)
        loss = F.cross_entropy(z, y)
        loss.backward()
        delta.data = (delta + alpha * delta.grad.sign()).clamp(-epsilon, epsilon)
        delta.grad.zero_()
    return x_seq + delta
```

#### 对抗对比损失 (ACP Loss)

```
对于每个批次中的三元组 (z_clean, z_evasion, z_benign):

L_ACP = -log [ exp(sim(z_clean, z_evasion)/τ) /
               (exp(sim(z_clean, z_evasion)/τ) + Σ_j exp(sim(z_clean, z_benign_j)/τ)) ]

其中:
- sim(a, b) = cosine_similarity(a, b)
- τ = 0.07 (温度参数)
- z_clean: clean malicious 的投影表示
- z_evasion: 同一 malicious 样本经随机规避攻击后的投影表示
- z_benign: benign 样本的投影表示

增强版本 (Hard Negative Mining):
L_ACP_hard = -log [ exp(sim(z_c, z_e)/τ) /
                    (exp(sim(z_c, z_e)/τ) + exp(sim(z_c, z_e_hardest)/τ) + Σ_j exp(sim(z_c, z_b_j)/τ)) ]

其中 z_e_hardest 是在5种规避攻击中，使sim(z_c, z_e)最小的那个
```

#### Stage 2 训练策略

```
数据配比:
- MAWI 背景样本: 30%   (降为背景约束，防止灾难性遗忘)
- Clean malicious: 25%
- Evasion malicious (5种各5%): 25%
- Clean benign: 20%

损失函数:
L_stage2 = λ1 * L_ACP        (对抗对比损失, 权重1.0)
         + λ2 * L_ipc_mawi   (MAWI对比约束, 权重0.3, 背景保持)
         + λ3 * L_evasion_cls(规避类型判别, 权重0.2, 辅助)

训练配置:
- 加载 Stage 1 backbone 权重
- Optimizer: AdamW, lr=5e-4 (比Stage1低，微调)
- Scheduler: CosineAnnealingLR
- Epochs: 15-20
- Batch size: 32
- 在线生成规避样本 (每个epoch随机选择攻击类型)
```

### 4.3 Stage 3: 联合校准

**目标**: 防止灾难性遗忘 + 防止过拟合规避模式

**数据**: 混合采样
- MAWI 背景样本: 20%
- CIC-IDS2017 clean 样本: 40% (benign + malicious各半)
- CIC-IDS2017 evasion 样本: 40% (5种攻击均匀)

**损失函数**:
```
L_stage3 = λ1 * L_cls       (分类交叉熵, 权重1.0)
         + λ2 * L_ewc       (EWC正则化, 权重0.5, 防遗忘)
         + λ3 * L_ACP       (对比保持, 权重0.3, 保持鲁棒性)
```

#### EWC (Elastic Weight Consolidation)
```python
# 计算 Fisher Information Matrix (在 Stage 2 结束后)
fisher_matrix = compute_fisher(model, stage2_data)

# EWC 正则化损失
L_ewc = (fisher_matrix[i] * (model.param[i] - stage2_params[i])**2).sum()
```

**训练配置**:
- 加载 Stage 2 权重
- Optimizer: SGD, lr=1e-4 (很小的学习率，仅做微调)
- Scheduler: ReduceLROnPlateau
- Epochs: 5-10 (短暂)
- Batch size: 32

**保存**: 最终模型权重，用于评测

---

## 五、评测方案

### 5.1 评测指标 (对齐Wedjat)

| 指标 | 公式 | 用途 |
|------|------|------|
| Precision | TP/(TP+FP) | 误报控制 |
| Recall | TP/(TP+FN) | 漏报控制 |
| F1-Score | 2*P*R/(P+R) | 综合评价 |

### 5.2 评测场景

#### 场景A: Clean条件下的检测性能
- 测试集: CIC-IDS2017 clean 测试集
- 目标: F1 不弱于 Wedjat (≥ Wedjat F1)

#### 场景B: 规避攻击条件下的鲁棒性 (核心)
- 对测试集malicious样本分别施加5种规避攻击:
  1. Padding Attack (3个强度: 10%, 30%, 50%)
  2. Timing Attack (3个强度: 10%, 30%, 50%)
  3. Splitting Attack (3个强度: threshold 800, 500, 300)
  4. Chaff Injection (3个强度: 10%, 20%, 30%)
  5. Adversarial PGD (3个epsilon: 0.05, 0.1, 0.2)
- 目标: 在所有规避条件下 F1 显著优于 Wedjat

#### 场景C: 跨数据集泛化性 (可选)
- 在 Wedjat 数据集上测试 (非训练域)
- 验证模型泛化能力

### 5.3 对比基线

| 基线方法 | 来源 | 说明 |
|----------|------|------|
| **Wedjat (BN)** | Wedjat代码 | 贝叶斯网络， Wedjat原方案 |
| **tFusion + RF** | tFusion代码 | tFusion预训练 + RandomForest分类 |
| **tFusion + RF + Adv** | 改造tFusion | tFusion + 对抗训练 (无对比) |
| **Raw RF** | sklearn | 随机森林 (无预训练，无融合) |
| **Raw MLP** | 自实现 | 多层感知机 (无预训练，有融合) |
| **AdvFusion (no ACP)** | 消融 | 去掉对抗对比预训练 |
| **AdvFusion (no Stage3)** | 消融 | 去掉联合校准 |
| **AdvFusion (full)** | 本文 | 完整三阶段方案 |

### 5.4 结果呈现格式

```
Table 1: Clean条件下的检测性能 (Precision, Recall, F1)
Table 2: 规避攻击条件下的鲁棒性 (每种攻击3个强度下的F1)
Table 3: 消融实验结果
Table 4: 跨数据集泛化性 (可选)
```

---

## 六、消融实验设计

| 编号 | 变体 | 验证什么 |
|------|------|---------|
| A1 | 去掉 Stage 2 (无ACP) | ACP 的贡献 |
| A2 | 去掉 Stage 3 (无校准) | 联合校准的贡献 |
| A3 | Stage 1 仅用 IPC (无MPP和CMP) | 多任务预训练的贡献 |
| A4 | 融合方式: Hadamard (tFusion原版) vs Cross-Attention | 融合改进的贡献 |
| A5 | ACP 中去掉 Hard Negative Mining | Hard Negative 的贡献 |
| A6 | ACP 中去掉 PGD 攻击 (仅4种启发式) | PGD对抗扰动的贡献 |

---

## 七、代码结构规划

```
Zours/
├── config/                          # 配置文件
│   ├── stage1_pretrain.yaml         # Stage 1 配置
│   ├── stage2_adversarial.yaml      # Stage 2 配置
│   ├── stage3_calibration.yaml      # Stage 3 配置
│   └── eval.yaml                    # 评测配置
│
├── data/                            # 数据处理
│   ├── __init__.py
│   ├── dataset.py                   # 统一Dataset类
│   ├── cicids_parser.py             # CIC-IDS2017 PCAP→JSON
│   ├── wedjat_parser.py             # Wedjat PCAP→JSON
│   ├── feature_extractor.py         # 三模态特征提取
│   └── evasion_generator.py         # 5种规避攻击生成
│
├── model/                           # 模型定义
│   ├── __init__.py
│   ├── packet_encoder.py            # Packet Transformer编码器
│   ├── flow_encoder.py              # Flow MLP编码器
│   ├── host_encoder.py              # Host MLP编码器
│   ├── cross_modal_fusion.py        # 跨模态注意力融合
│   ├── projection_head.py           # 对比学习投影头
│   ├── detection_head.py            # 分类头
│   ├── evasion_discriminator.py     # 规避判别头
│   └── advfusion.py                 # 完整模型组装
│
├── loss/                            # 损失函数
│   ├── __init__.py
│   ├── contrastive_loss.py          # InfoNCE / ACP损失
│   ├── masked_prediction.py         # MPP损失
│   ├── cross_modal_loss.py          # CMP损失
│   └── ewc.py                       # EWC正则化损失
│
├── train/                           # 训练脚本
│   ├── __init__.py
│   ├── stage1_pretrain.py           # Stage 1 训练
│   ├── stage2_adversarial.py        # Stage 2 训练
│   └── stage3_calibration.py        # Stage 3 训练
│
├── eval/                            # 评测脚本
│   ├── __init__.py
│   ├── evaluate.py                  # 主评测逻辑
│   ├── metrics.py                   # F1/P/R计算
│   └── visualize.py                 # 结果可视化
│
├── baselines/                       # 基线方法
│   ├── run_wedjat.py                # Wedjat基线
│   ├── run_tfusion.py               # tFusion基线
│   └── run_sklearn.py               # RF/MLP基线
│
├── utils/                           # 工具函数
│   ├── __init__.py
│   ├── common.py                    # 通用工具
│   └── logger.py                    # 日志
│
├── run_pipeline.py                  # 一键运行完整流水线
└── EXPERIMENT_DESIGN.md             # 本文档
```

---

## 八、实验执行计划

### Phase 0: 数据准备 (预计1-2天)
1. 编写 CIC-IDS2017 PCAP 解析器 → 统一JSON格式
2. 验证 MAWI JSON 格式兼容性
3. 编写 Wedjat 数据转换器 (可选)
4. 统一数据加载接口

### Phase 1: 模型实现 (预计2-3天)
1. 实现三模态编码器 (参考tFusion)
2. 实现跨模态注意力融合 (改进tFusion)
3. 实现完整 AdvFusion 模型
4. 单元测试各模块

### Phase 2: 规避攻击实现 (预计1天)
1. 实现5种规避攻击生成器
2. 验证攻击有效性

### Phase 3: 三阶段训练 (预计3-5天)
1. Stage 1: MAWI 预训练
2. Stage 2: 对抗对比预训练
3. Stage 3: 联合校准

### Phase 4: 评测与消融 (预计2-3天)
1. Clean条件评测
2. 规避攻击条件评测
3. 消融实验
4. 基线对比
5. 结果可视化

### Phase 5: 分析与论文素材 (预计2天)
1. t-SNE/UMAP表示空间可视化
2. 注意力权重可视化
3. 各阶段表示质量分析

---

## 九、关键设计决策与理由

| 决策 | 选择 | 理由 |
|------|------|------|
| d_model | 128 (而非tFusion的100) | 128是2的幂，GPU友好；更大的表征空间有利于区分规避样本 |
| 融合方式 | 真正的交叉注意力 (而非Hadamard) | Hadamard无法建模Q-K之间的复杂关联；交叉注意力是更标准、更强的融合 |
| Stage 1 预训练 | 多任务(MPP+CMP+IPC) | 单一IPC不够充分；MPP让模型理解包序列，CMP强制模态对齐 |
| Stage 2 对抗策略 | 5种攻击在线生成 | 每个epoch随机选攻击类型，增加训练多样性，避免过拟合特定攻击 |
| Stage 3 校准 | EWC + 低学习率 | EWC显式防止遗忘Stage 1&2知识；低lr确保仅微调不重学 |
| 评测指标 | F1/P/R (对齐Wedjat) | 直接可比，便于论证"不弱于Wedjat、优于规避条件" |

---

## 十、预期贡献总结

1. **新框架 AdvFusion**: 首个将多模态流量融合与对抗对比预训练结合的恶意流量检测框架
2. **对抗对比预训练 (ACP)**: 显式将规避鲁棒性注入表示空间的新方法
3. **三阶段渐进训练**: 从通用表征 → 规避鲁棒 → 联合校准的系统性训练范式
4. **全面评测**: 在5种规避攻击 × 3个强度下，证明 AdvFusion 的鲁棒性优势
5. **改进的跨模态融合**: 将tFusion的Hadamard积升级为真正的交叉注意力

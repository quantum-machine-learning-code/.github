# Quantum Machine Learning Code

[English](README_EN.md) | 简体中文

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/quantum-machine-learning-code/.github/main/assets/quantum-avatar-dark.png">
    <img src="https://raw.githubusercontent.com/quantum-machine-learning-code/.github/main/assets/quantum-avatar.png" alt="Quantum Machine Learning Code mark" width="120">
  </picture>
</p>

> 公开的量子机器学习受控基准组织。
> **Reproducible quantum–classical ML baselines — measured, not marketed.**

![PennyLane](https://img.shields.io/badge/PennyLane-0.45-9b59b6)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
![Hardware](https://img.shields.io/badge/quantum%20hardware-not%20required-success)

---

## 三范式 × 双模态研究框架

本组织在纯 CPU 模拟与严格受控消融协议下，跨视觉/量子多体态与序列/注意力双赛道，分离以下三类范式：

| 范式 | 核心定义 | 视觉 / 量子多体态与硬件赛道（[`quantum-mnist`](https://github.com/quantum-machine-learning-code/quantum-mnist)） | 序列 / 注意力赛道（[`quantum-llm`](https://github.com/quantum-machine-learning-code/quantum-llm)） |
| --- | --- | --- | --- |
| **Regime I · 经典在经典上** | 精确去量子化替身、同预处理与等参经典对照 | 无缩放二次核、48 参局部滤波、双 BN 等宽 CNN、96 参三角网、局域期望与全态 Oracle | 12 参 1-/2-体截断三角替身、对齐 Tanh、非负实数 MPS、RNN、$SO(9)$ 正交 SSM、经典点积/重叠/线性注意力 |
| **Regime II · 经典移植到量子** | 经典主干嵌入 VQC 或混合替换，单变量对齐 | 10 比特振幅 VQC（含 200/1000 shots）、8 比特局部 Patch VQC、双 BN 混合 CNN+VQC | L0 因果卷积 + 4 比特 VQC（字符 LM / 模 112 加法）、L1 测量反馈循环、5 比特 `CSWAP` 混合注意力 |
| **Regime III · 量子原生在量子上** | 零经典 MLP 拐杖，以纠缠、干涉与相干演化为核心 | 1D Cluster-Ising SPT **Cong-et-al. QCNN**、6 比特纠缠 IQP 核、4 比特深度重上传 Born 分类器 + 4 拓扑 SABRE / 去极化噪声 | **自回归 MPS 玻恩机**（Periodic-4 / Dyck-1）、**真正 L2 幺正 SSM**（POVM）、**相干 LCU+QSVT Quixer 注意力** |

---

## 正式实验报告索引（7 篇独立 IMRaD 报告 + QML 可复现核查表）

完整数字、逐种子明细与 300-dpi 配图均保存在各子仓报告与归档 JSON 中，本页仅作高层导航：

| 仓库 | 正式报告 | 核心研究问题与实测判定（5 独立种子，Holm-Bonferroni 校正） |
| --- | --- | --- |
| `quantum-mnist` | [**报告 01**：MNIST 三范式基准](https://github.com/quantum-machine-learning-code/quantum-mnist/blob/main/docs/reports/01_mnist_three_regimes_report.md) | 经典图像上范式 II 无量子优势：10 比特振幅 VQC 落后于去量子化二次核（`0.776` vs `0.916`），且在 200 shots 下骤降 `−36.7 pt`（$p_{\text{Holm}}=0.00034$）；零封装深度重上传（`0.618`）与 `stride2` 12 边 IQP 核（`0.738`）均持平等参/同预处理经典基线。 |
| `quantum-mnist` | [**报告 02**：Cluster-Ising SPT QCNN](https://github.com/quantum-machine-learning-code/quantum-mnist/blob/main/docs/reports/02_cluster_ising_qcnn_report.md) | 原生 1D Cluster-Ising $n=8$ 周期链拓扑相分类：36 参零经典头 QCNN（1 QWC 基）解析准确率 **`0.997`**（200 shots `0.963`），显著击败单比特局域线性/MLP 基线（`+30.5 pt` / `+8.0 pt`, $p_{\text{Holm}} \le 0.0068$）并逼近 $O(2^n)$ 全态 Oracle（`1.000`）。 |
| `quantum-mnist` | [**报告 03**：硬件拓扑与去极化噪声](https://github.com/quantum-machine-learning-code/quantum-mnist/blob/main/docs/reports/03_hardware_topology_noise_report.md) | 4 拓扑双向 SABRE SWAP 路由 × `default.mixed` 去极化仿真：重六边形 / 一维链令全连接 15 边 IQP 核物理 2Q 门膨胀 `2.90×` / `3.40×`（8 比特 QFT 达 `3.03×` / `3.63×`），核非对角标准差保留比塌缩至 **`5.25%`** / **`3.45%`**（准确率跌 `−11.4 pt`, $p_{\text{Holm}}=0.034$）；QCNN 解析准确率维持 `0.995–0.997`（交错局域 2Q 噪声仍引发轻微边界翻转）。 |
| `quantum-llm` | [**报告 01**：Regime II L0 混杂清算](https://github.com/quantum-machine-learning-code/quantum-llm/blob/main/docs/reports/01_regime2_l0_vqc_confound_report.md) | 独立字符语料与模 112 加法严格对齐：仅引入固定 5× 缩放与近恒等初始化混杂就拉大泛化间隙 `+0.125` nats（$p_{\text{Holm}}=0.0097$）；消除混杂后，4 比特纠缠 VQC（理论跨越 $3^4=81$ 维傅里叶空间）与 12 参 1-/2-体截断经典三角替身验证集无差异（`2.480` vs `2.483`, $p_{\text{Holm}}=0.895$），模拟器慢 **20.7×**。 |
| `quantum-llm` | [**报告 02**：L1 Bloch 球通道诊断](https://github.com/quantum-machine-learning-code/quantum-llm/blob/main/docs/reports/02_l1_bloch_channel_probe_report.md) | 解析证明在首步初态 $s=0$ 与零纠缠 $w=0$ 下，`RZ+Z` 与 `RZ+X` 的状态一阶导数均严格为零，唯共轭读出 `RZ+Y` 保持 $O(1)$ 响应；修复后延迟回忆 ID 准确率由 `0.500` 升至 `0.750`（`RZ+Y`）/ `0.900`（`RY+Z`），但仍受逐步测量坍缩制约。 |
| `quantum-llm` | [**报告 03**：MPS 玻恩机与 L2 幺正 SSM](https://github.com/quantum-machine-learning-code/quantum-llm/blob/main/docs/reports/03_regime3_born_and_unitary_ssm_report.md) | Periodic-4（固定键维 $\chi\le 3$）与 Dyck-1 实证复/负振幅相消干涉表征优势（OOD KL `0.095` vs 非负 $\chi=3$ `0.393`, $p_{\text{Holm}}=0.025$）；真正 L2 3 比特幺正 SSM（零 MLP、QR 正交 POVM）在非阿贝尔 $S_3$（OOD $T=16$）与延迟回忆（OOD `pad=8`）均达 **`1.000`**，显著击败 L0/L1/RNN 并持平同维 $SO(9)$ 正交对照。 |
| `quantum-llm` | [**报告 04**：量子自注意力三范式基准](https://github.com/quantum-machine-learning-code/quantum-llm/blob/main/docs/reports/04_quantum_attention_benchmark_report.md) | 零重叠键值联想回忆（$T=6\to 10$）：SWAP-Test 解析等价经典平方重叠注意力（`1.000`）且受 $O(T^2 S)$ 有限 shot 测量墙制约；零 Softmax/MLP 的 LCU+QSVT Quixer 达 **`0.991`**（后选择 $p_{\text{succ}}=0.423 / 0.395$，依赖查询无关静态词元门控与词元→哈密顿量查表参数）。 |

> 声明：`quantum-llm` **不是**可对话大语言模型，而是受控量子序列建模与自注意力方法学基准。

---

## 跨仓库理论前提与诚实物理边界

1. **单拷贝振幅编码的归一化二次型边界（前提显式化）**：对非零原始输入 $x \in \mathbb{R}^d \setminus \{0\}$，单拷贝 `AmplitudeEmbedding` 先将其映射至单位球面 $\hat{x} = x / \|x\|_2$；随后施加任意不含数据重上传的 CPTP 量子通道与厄米观测量读出，其期望值严格为**单位球面向量 $\hat{x}$ 上的齐次二次型** $\hat{x}^\top A \hat{x}$（即原始 $x$ 上的 0 次齐次瑞利商 $x^\top A x / \|x\|_2^2$），且真机装载任意 $2^n$ 维经典向量需 $O(2^n)$ 深度或 QRAM。
2. **规范可观测量与 QWC 对齐**：两仓规范同基两体读出（`z+x+y+zzall+xxall+yyall`：4 比特 30 维 / 10 比特 165 维）经 `count_qwc_groups()` 校验严格为 **3 个 QWC 测量基**；IQP 电路的 `stride2`（12 边/层，报告 01）与 `full`（15 边/层，报告 03）变体由共享工厂显式参数化。
3. **局域噪声、张量网络与 FTQC / QRAM 边界**：全局去极化与终端对称读出翻转严格缩放极化幅值并保号，但交错局域两比特去极化按不等速率衰减不同 Pauli 权重，可翻转近边界决策；1D MPS 收缩为经典多项式 $O(TV\chi^3)$ 的固定键维干涉压缩优势而非硬件加速；将 L2 幺正 SSM 或 LCU+QSVT Quixer 扩展至指数维希尔伯特空间与长序列均依赖容错量子计算（FTQC）、振幅放大 $O(1/\sqrt{p_{\text{succ}}})$ 与 QRAM。
4. **统计与复现铁律**：构造前设种子、零测试集泄露、显式拆解「量子 / 经典封装 / 预处理拟合」参数、核心统计原语由各仓 `qml_lab/stats.py` 单点实现——在 $n=5$ 小样本离散指标上显式报告精确符号翻转置换下界（双侧 $1/16 = 0.0625$、单侧 $1/32 = 0.03125$），严禁在零方差分离处硬编码 `p = 0.0`。

---

## 仓库与统一快速复现

| 仓库 | 内容与独立报告 | CI 验证 | 许可 |
| --- | --- | --- | --- |
| [quantum-mnist](https://github.com/quantum-machine-learning-code/quantum-mnist) | 三范式视觉 / SPT 基准 + 4 拓扑 SABRE 与 `default.mixed` 噪声 · [3 篇正式报告](https://github.com/quantum-machine-learning-code/quantum-mnist/tree/main/docs/reports) | `ruff` + 离线 `pytest` | MIT |
| [quantum-llm](https://github.com/quantum-machine-learning-code/quantum-llm) | 对齐 L0/L1、MPS 玻恩机、L2 幺正 SSM、SWAP-Test / Quixer 注意力 · [4 篇正式报告](https://github.com/quantum-machine-learning-code/quantum-llm/tree/main/docs/reports) | `ruff` + 离线 `pytest` | MIT |
| `.github` | 组织主页、视觉资产与跨仓治理约定（本仓库） | `py_compile` + `ruff` | MIT |

```bash
# 1) quantum-mnist（Python 3.11+，纯 CPU 离线复现）
git clone https://github.com/quantum-machine-learning-code/quantum-mnist.git && cd quantum-mnist
python3 -m venv .venv
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e ".[dev]"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -v
.venv/bin/python experiments/benchmark_three_regimes.py --data-source idx --workers 5 --archive docs/three_regimes_metrics.json
.venv/bin/python experiments/benchmark_hardware_topology.py --data-source idx --workers 20 --archive docs/hardware_topology_metrics.json

# 2) quantum-llm（Python 3.11+，纯 CPU 离线复现；建议 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 且 --workers <= 4）
git clone https://github.com/quantum-machine-learning-code/quantum-llm.git && cd quantum-llm
python3 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e ".[dev]"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -v
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python experiments/matched_task2.py --workers 4
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python experiments/benchmark_quantum_native_seq.py --workers 4
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python experiments/benchmark_quantum_attention.py --workers 4
```

> 所有主脚本均支持 `--quick` 离线冒烟（产物写 `results/`，不覆盖 `docs/`）。欢迎提 issue 与 PR，新增实验请遵循各仓库 `AGENTS.md` 与 `CONTRIBUTING.md`。

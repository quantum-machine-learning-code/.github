# Quantum Machine Learning Code

English | [简体中文](README.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/quantum-machine-learning-code/.github/main/assets/quantum-avatar-dark.png">
    <img src="https://raw.githubusercontent.com/quantum-machine-learning-code/.github/main/assets/quantum-avatar.png" alt="Quantum Machine Learning Code mark" width="120">
  </picture>
</p>

> Open organization for strictly controlled quantum machine learning benchmarks.
> **Reproducible quantum–classical ML baselines — measured, not marketed.**

![PennyLane](https://img.shields.io/badge/PennyLane-0.45-9b59b6)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
![Hardware](https://img.shields.io/badge/quantum%20hardware-not%20required-success)

---

## Unified Three-Regime × Two-Modality Framework

Under pure-CPU simulation and strict single-variable ablation controls, this organization separates three regimes across vision / quantum-many-body states and sequence / attention tracks:

| Regime | Core Definition | Vision / Quantum-State & Hardware Track ([`quantum-mnist`](https://github.com/quantum-machine-learning-code/quantum-mnist)) | Sequence / Attention Track ([`quantum-llm`](https://github.com/quantum-machine-learning-code/quantum-llm)) |
| --- | --- | --- | --- |
| **Regime I · Classical-on-Classical** | Exact dequantized surrogates, matched preprocessing & parameter-matched baselines | Unscaled degree-2 kernel, 48-param patch filter, dual-BN CNN, 96-param trig net, local & full-state oracles | 12-param 1-/2-body truncated trig surrogate, matched Tanh, non-negative MPS, RNN, $SO(9)$ Orthogonal SSM, Dot/Overlap/Linear attention |
| **Regime II · Classical-Algo-on-Quantum** | Classical backbones with VQC or hybrid swaps under single-variable matching | 10-qubit amplitude VQC (incl. 200/1000 shots), 8-qubit local Patch VQC, dual-BN Hybrid CNN+VQC | L0 causal Conv1d + 4-qubit VQC (char LM / mod-112 addition), L1 measurement-feedback RNN, 5-qubit `CSWAP` hybrid attention |
| **Regime III · Quantum-Native-on-Quantum** | Zero classical MLP crutches; entanglement, interference & coherent evolution | 1D Cluster-Ising SPT **Cong-et-al. QCNN**, 6-qubit entangling IQP kernel, 4-qubit deep re-uploading Born classifier + 4-topology SABRE / depolarizing noise | **Autoregressive MPS Born Machines** (Periodic-4 / Dyck-1), **True L2 Unitary SSM** (POVM), **Coherent LCU+QSVT Quixer Attention** |

---

## Formal Experimental Reports (7 Standalone IMRaD Reports + QML Checklists)

Full per-seed tables, JSON archives, and 300-dpi figures live in each repository; this page provides a high-level index:

| Repo | Formal Report | Research Question & Controlled Verdict (5 Seeds, Holm-Bonferroni) |
| --- | --- | --- |
| `quantum-mnist` | [**Report 01**: MNIST Three-Regime Benchmark](https://github.com/quantum-machine-learning-code/quantum-mnist/blob/main/docs/reports/01_mnist_three_regimes_report.md) | No Regime II advantage on classical images: 10-qubit amplitude VQC trails the dequantized quadratic kernel (`0.776` vs `0.916`) and drops `−36.7 pt` at 200 shots ($p_{\text{Holm}}=0.00034$); zero-wrapper deep re-uploading (`0.618`) and the 12-edge `stride2` IQP kernel (`0.738`) tie matched classical baselines. |
| `quantum-mnist` | [**Report 02**: Cluster-Ising SPT QCNN](https://github.com/quantum-machine-learning-code/quantum-mnist/blob/main/docs/reports/02_cluster_ising_qcnn_report.md) | Native 1D Cluster-Ising $n=8$ periodic-chain SPT classification: 36-param zero-wrapper QCNN (1 QWC basis) reaches **`0.997`** analytic (`0.963` at 200 shots), Holm-significantly beating 1-body local linear/MLP baselines (`+30.5 pt` / `+8.0 pt`, $p_{\text{Holm}} \le 0.0068$) and approaching the $O(2^n)$ full-state oracle (`1.000`). |
| `quantum-mnist` | [**Report 03**: Hardware Topology & Noise](https://github.com/quantum-machine-learning-code/quantum-mnist/blob/main/docs/reports/03_hardware_topology_noise_report.md) | 4-topology bidirectional SABRE SWAP routing × `default.mixed` depolarizing noise: Heavy-Hex / linear-chain inflate all-to-all 15-edge IQP physical 2Q gates `2.90×` / `3.40×` (8-qubit QFT `3.03×` / `3.63×`), collapsing IQP kernel spread to **`5.25%`** / **`3.45%`** (`−11.4 pt`, $p_{\text{Holm}}=0.034$); QCNN holds `0.995–0.997` (with minor boundary flips under interleaved local 2Q noise). |
| `quantum-llm` | [**Report 01**: Regime II L0 Confound Audit](https://github.com/quantum-machine-learning-code/quantum-llm/blob/main/docs/reports/01_regime2_l0_vqc_confound_report.md) | Independent char-LM and mod-112 addition controls: fixed 5× scaling + near-identity init alone inflates generalization gap by `+0.125` nats ($p_{\text{Holm}}=0.0097$); once matched, 4-qubit entangled VQC (spanning up to $3^4=81$ Fourier terms) ties the 12-param 1-/2-body truncated trig surrogate (`2.480` vs `2.483`, $p_{\text{Holm}}=0.895$) at **20.7×** simulator cost. |
| `quantum-llm` | [**Report 02**: L1 Bloch-Sphere Channel Probe](https://github.com/quantum-machine-learning-code/quantum-llm/blob/main/docs/reports/02_l1_bloch_channel_probe_report.md) | Proves analytically that at initial state $s=0$ and zero entanglement $w=0$, first-order state derivatives vanish identically for `RZ+Z` and `RZ+X` while conjugate `RZ+Y` remains $O(1)$; fixing this lifts delayed-recall ID accuracy from `0.500` to `0.750` (`RZ+Y`) / `0.900` (`RY+Z`), still limited by per-step collapse. |
| `quantum-llm` | [**Report 03**: MPS Born Machine & L2 Unitary SSM](https://github.com/quantum-machine-learning-code/quantum-llm/blob/main/docs/reports/03_regime3_born_and_unitary_ssm_report.md) | Periodic-4 (fixed bond dimension $\chi\le 3$) and Dyck-1 demonstrate destructive-interference representation gains (OOD KL `0.095` vs non-negative $\chi=3$ `0.393`, $p_{\text{Holm}}=0.025$); true L2 3-qubit Unitary SSM (0 MLP, QR-orthonormal POVM) hits **`1.000`** on non-Abelian $S_3$ (OOD $T=16$) and delayed recall (OOD `pad=8`), beating L0/L1/RNN and tying $SO(9)$ orthogonal control. |
| `quantum-llm` | [**Report 04**: Quantum Self-Attention Benchmark](https://github.com/quantum-machine-learning-code/quantum-llm/blob/main/docs/reports/04_quantum_attention_benchmark_report.md) | Zero-overlap KV associative recall ($T=6\to 10$): SWAP-Test equals classical squared-overlap attention (`1.000`) and hits an $O(T^2 S)$ finite-shot wall; Softmax/MLP-free LCU+QSVT Quixer reaches **`0.991`** ($p_{\text{succ}}=0.423 / 0.395$, using query-independent static token gating and classical token-to-Hamiltonian lookup tables). |

> Scope disclaimer: `quantum-llm` is **not** a conversational LLM — it is a controlled quantum sequence modeling and self-attention methodological benchmark.

---

## Cross-Repo Theoretical Premises & Honest Physical Boundaries

1. **Normalized Domain of the Single-Copy Quadraticity Ceiling**: For raw nonzero input $x \in \mathbb{R}^d \setminus \{0\}$, single-copy `AmplitudeEmbedding` prepares the unit-sphere state $|\psi(\hat{x})\rangle$ with $\hat{x} = x / \|x\|_2$. Any subsequent CPTP channel (without data re-uploading) plus Hermitian observable readout is strictly a **homogeneous degree-2 quadratic form in $\hat{x} = x / \|x\|_2$** — equivalently a scale-invariant degree-0 Rayleigh quotient $x^\top A x / \|x\|_2^2$ in raw $x$ — while physical state preparation requires $O(2^n)$ depth or QRAM.
2. **Aligned Canonical Observables & Explicit Circuit Identity**: Both repositories share identical canonical two-body homogeneous observables (`z+x+y+zzall+xxall+yyall`: 30 ops on 4q, 165 ops on 10q), verified at **3 QWC bases** via `count_qwc_groups()`. IQP circuit variants (`stride2` 12 edges/rep in Report 01 vs `full` 15 edges/rep in Report 03) are explicitly parameterized via a single shared factory.
3. **Local Noise, Tensor Networks, and FTQC / QRAM Limits**: Global depolarizing noise and symmetric final-wire readout bit-flips rescale Bloch polarization uniformly and preserve sign analytically, whereas interleaved local 2Q depolarizing noise attenuates distinct Pauli weights unevenly and can flip near-boundary predictions. 1D MPS scales classically as $O(TV\chi^3)$ (fixed-$\chi$ interference compression, not hardware speedup). Scaling L2 Unitary SSM or LCU+QSVT Quixer to exponential Hilbert spaces and long contexts requires FTQC, $O(1/\sqrt{p_{\text{succ}}})$ amplitude amplification, and QRAM.
4. **Statistical & Reproducibility Guardrails**: Seed before model construction; zero test peeking; explicit `Quantum / Classical Wrapper / Preprocessing` parameter splits; shared `qml_lab/stats.py` reporting exact nonparametric sign-flip floors at $n=5$ ($1/16 = 0.0625$ two-sided / $1/32 = 0.03125$ one-sided) and never fabricating `p = 0.0` on zero-variance separation.

---

## Repositories & Unified Quickstart

| Repository | Scope & Formal Reports | Offline CI | License |
| --- | --- | --- | --- |
| [quantum-mnist](https://github.com/quantum-machine-learning-code/quantum-mnist) | Three-regime vision / SPT benchmark + 4-topology SABRE & `default.mixed` noise · [3 Formal Reports](https://github.com/quantum-machine-learning-code/quantum-mnist/tree/main/docs/reports) | `ruff` + offline `pytest` | MIT |
| [quantum-llm](https://github.com/quantum-machine-learning-code/quantum-llm) | Matched L0/L1, MPS Born Machine, L2 Unitary SSM, SWAP-Test / Quixer Attention · [4 Formal Reports](https://github.com/quantum-machine-learning-code/quantum-llm/tree/main/docs/reports) | `ruff` + offline `pytest` | MIT |
| `.github` | Organization profile, visual assets & cross-repo governance (this repo) | `py_compile` + `ruff` | MIT |

```bash
# 1) quantum-mnist (Python 3.11+, offline CPU reproduction)
git clone https://github.com/quantum-machine-learning-code/quantum-mnist.git && cd quantum-mnist
python3 -m venv .venv
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e ".[dev]"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -v
.venv/bin/python experiments/benchmark_three_regimes.py --data-source idx --workers 5 --archive docs/three_regimes_metrics.json
.venv/bin/python experiments/benchmark_hardware_topology.py --data-source idx --workers 20 --archive docs/hardware_topology_metrics.json

# 2) quantum-llm (Python 3.11+, offline CPU reproduction; set OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 and --workers <= 4)
git clone https://github.com/quantum-machine-learning-code/quantum-llm.git && cd quantum-llm
python3 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e ".[dev]"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -v
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python experiments/matched_task2.py --workers 4
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python experiments/benchmark_quantum_native_seq.py --workers 4
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python experiments/benchmark_quantum_attention.py --workers 4
```

> All primary scripts support `--quick` offline smoke runs writing to `results/` without overwriting `docs/`. Issues and PRs are welcome; please follow each repository's `AGENTS.md` and `CONTRIBUTING.md`.

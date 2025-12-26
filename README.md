
# Helios-Dx: Hybrid Quantum-Classical & Privacy-Preserving Medical AI Evaluation

**Status:** CLOSED (v1.0)  
**License:** MIT / Research Use Only  
**Git Tag:** `v1.0-research-closed`

## 1. Project Overview
Helios-Dx is a **systems engineering reference artifact** designed to evaluate the integration of Variational Quantum Circuits (VQC) and Fully Homomorphic Encryption (FHE) within modern medical imaging pipelines. The project does **not** claim quantum advantage or clinical readiness. Instead, it serves as a controlled testbed for measuring the architectural, cryptographic, and robustness trade-offs of hybrid quantum-classical systems using standard benchmarks (PneumoniaMNIST).

The repository implements a "Split-Compute" architecture, enforcing a strict boundary between:
1.  **High-Performance Feature Extraction** (Classical, Client-side)
2.  **Privacy-Preserving Inference** (Encrypted, Server-side)
3.  **Quantum-Enhanced Processing** (Simulated VQC, Server-side)

## 2. Architecture Summary

| Component | Technology | Implementation |
| :--- | :--- | :--- |
| **Backbone** | Classical CNN | ConvNeXt-Tiny (Frozen, Pretrained) |
| **Bottleneck** | Dim Reduction | Linear (768 $\to$ 4) + Tanh |
| **Head (Variant A)** | Classical | Linear (4 $\to$ 2) |
| **Head (Variant B)** | Quantum | 4-Qubit Variational Circuit (PennyLane) |
| **Privacy** | FHE | Concrete-ML (Zama) |
| **Data Ops** | Deterministic | RSNA / MedMNIST Ingestion |

**Design Philosophy:** The system prioritizes **modularity and reproducibility** over raw accuracy maximization.

## 3. Experimental Campaigns & Findings

### A. Ablation Study (Quantum vs Classical)
*   **Goal:** Determine if replacing the final classification head with a VQC adds expressive power.
*   **Result (Null):** The VQC-based head achieved accuracy parity (~85-94% depending on split) with the classical linear head but introduced significant computational overhead (simulation).
*   **Conclusion:** For this task/architecture, the frozen ConvNeXt backbone provides linearly separable features, rendering the VQC redundant.

### B. Multitask Learning
*   **Goal:** Test if a shared quantum backbone improves generalization across tasks.
*   **Result (Negative/Null):** No significant positive transfer was observed compared to independent classical heads.

### C. Industry Hardening & FHE
*   **Goal:** Implement a strictly privacy-preserving inference pipeline.
*   **Result (Success):** The architecture successfully compiles to FHE utilizing 4-bit quantization and Polynomial activations ($x^2$).
*   **Constraint:** Native FHE execution requires Linux/x86_64 with AVX2/AVX512. Execution on Apple Silicon (via QEMU) verified the *compilation pipeline* but failed at runtime due to emulation instability.

### D. Quantum Noise Resilience
*   **Goal:** Compare degradation of Classical vs Quantum models under physically realistic noise.
*   **Result (Null):**
    *   Classical (Weight Jitter $p=0.05$): **0.16%** drop.
    *   Quantum (Depolarizing $p=0.05$): **0.64%** drop.
*   **Conclusion:** Both architectures are highly robust. No "Quantum Advantage" in robustness was observed for this specific circuit depth.

## 4. Limitations
*   **Dataset Scale:** Experiments were limited to 2D MNIST-like medical datasets (PneumoniaMNIST).
*   **Simulation Only:** All quantum components utilized `default.mixed` simulation. No real QPU execution was performed.
*   **FHE Constraints:** Encrypted inference latency is theoretically estimated (~240ms on Server CPU) based on architectural complexity, not direct measurement on the dev host.
*   **Clinical Efficacy:** This is a computer science engineering study, not a radiology study.

## 5. What This Project Proves / Does Not Prove
**Proves:**
*   Feasibility of end-to-end "Cryptographically Native" pipelines.
*   Extreme dimensionality reduction (768 $\to$ 4) is viable for binary medical classification.
*   Quantum layers can replace classical layers without catastrophic failure (Functional Parity).

**Does Not Prove:**
*   Quantum Advantage (Speed or Accuracy).
*   Superiority of VQCs over classical MLps.
*   Benefit of FHE in real-time constraints (<50ms).

## 6. Reproducibility
*   **Docker:** `docker compose up` builds the hardened environment.
*   **Experiments:** Scripts in `src/research/` are deterministic (seeded).
*   **Requirements:** See `deploy_requirements.txt`.

## 7. Project Status
**CLOSED** as of December 2025.
No further maintenance or feature additions are planned.

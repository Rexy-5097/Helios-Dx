
# Helios-Dx

**Controlled Evaluation of Hybrid Quantum–Classical Medical Inference under Noise and Privacy Constraints**

**Status:** CLOSED (v1.0)  
**License:** MIT  
**Citation:** See `CITATION.cff`

---

## ⚠️ Important Disclaimers

*   **This project reports null results.** No consistent quantum advantage was observed over classical baselines.
*   **No quantum advantage is claimed.** Architectures are functionally equivalent in capacity and performance.
*   **Quantum experiments are simulation-only.** All quantum circuits were executed using the `default.mixed` simulator (PennyLane).
*   **This is NOT clinically validated.** This repository is a systems engineering artifact, not a medical device.

---

## 1. Project Overview
Helios-Dx is a specialized research instrument designed to measure the architectural trade-offs of embedding Variational Quantum Circuits (VQC) and Fully Homomorphic Encryption (FHE) into standard medical imaging pipelines. The system implements a "Split-Compute" architecture, separating high-performance feature extraction (Classical/Client) from secure classification (Quantum-FHE/Server).

## 2. Architecture & Methodology

### Pipeline

```mermaid
graph LR
    Source[("MedMNIST / S3")] --> Ingest["Data Ingestion\nsrc/data/fetch.py\n(SHA-256 snapshot)"]
    Ingest --> Drift["Drift Detection\n(pixel distribution vs. reference)"]
    Drift -->|"drift > threshold\nor forced"| Train["Training Loop\nsrc/train.py"]
    Train --> Factory["Model Factory\nsrc/deploy/factory.py"]
    Factory --> Deploy["FHE Artifacts\n(Concrete-ML compiled)"]

    subgraph Sentinel["src/services/sentinel.py — daily scheduler"]
        Ingest
        Drift
        Train
        Factory
    end

    subgraph Kernel["Swappable Classification Kernel (4 -> 2)"]
        Backbone["ConvNeXt-Tiny\n(frozen, 768-dim features)"] --> Bottleneck["Linear(768 -> 4) + Tanh"]
        Bottleneck --> Classical["Classical: Linear(4 -> 2)"]
        Bottleneck --> Quantum["Quantum: 4-qubit VQC\n(PennyLane default.mixed)"]
    end

    Train -.-> Kernel
```

The backbone is frozen deliberately: only the small classification head (~30 parameters) is trainable, which is also the only part exposed to the FHE/quantum kernel. This keeps the privacy-sensitive surface area small regardless of which kernel is active.

### Hybrid Architecture
*   **Backbone:** ConvNeXt-Tiny (Pretrained, Frozen). Handles feature extraction from DICOM images.
*   **Bottleneck:** Extreme reduction ($768 \to 4$) to enable FHE compatibility.
*   **Heads:**
    *   *Classical A:* Linear(4 $\to$ 2).
    *   *Quantum B:* 4-Qubit Strongly Entangling Layers + Measurement.
*   **Security:** Concrete-ML (Zama) for homomorphic compilation.

### Ablation Methodology
We systematically replaced the classification head while keeping the backbone frozen. Parameters were capacity-matched (~30 trainable params each). Both models were trained to convergence using the same optimizer and seed.

### Noise Resilience Experiment (Phase 9)
We subjected both validated models to physically realistic noise:
*   **Classical:** Gaussian weight jitter ($\sigma \in [0.0, 0.05]$).
*   **Quantum:** Depolarizing channel noise ($p \in [0.0, 0.05]$).
*   **Result:** Both models exhibited high robustness (>84% accuracy) with **no statistically significant difference** in degradation rates. The "Quantum Resilience" hypothesis was not supported.

## 3. Deployment Constraints

### FHE Integration
The system compiles to a valid FHE circuit using Polynomial Activations ($x^2$).
*   **Plaintext Latency:** ~213ms (Architecture limit).
*   **Theoretical FHE Latency:** ~240ms (Server-grade CPU).
*   **Constraint:** Native execution requires Linux x86_64 with AVX2/AVX512. Execution on Apple Silicon (ARM64) is currently blocked by emulation incompatibilities (LLVM SegFaults).

### Hardware Requirements
*   **Training:** Standard GPU/CPU (Mac M1/M2 supported).
*   **Encrypted Inference:** Intel/AMD CPU with AVX support. QPU (Quantum Processor) optional (interface via PennyLane).

## 4. Key Findings

1.  **Null Result:** VQCs do not improve accuracy or robustness for transfer learning on linearly separable features.
2.  **Engineering Success:** Extreme features (4-dim) retain ~85% diagnostic signal for binary tasks (PneumoniaMNIST).
3.  **Privacy Viability:** The "Split-Compute" model is the only practical path for near-term FHE medical AI.

## 5. Reproducibility
The repository is structured to be archival and reproducible:
*   `src/research/`: Contains deterministic experiment scripts.
*   `results/`: Regenerated locally by the experiment scripts (raw CSVs and plots are git-ignored, not committed — see `.gitignore`).
*   `Dockerfile`: Provides the build environment used for the FHE deployment path.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for full component-level design and the data-integrity/checksum scheme, and [`docs/engineering-log/`](docs/engineering-log/) for phase-by-phase experiment notes.

---

**Project Status: CLOSED — No further experiments planned.**

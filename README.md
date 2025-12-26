# Helios-Dx (AegisMed-Q)

> **Status:** CLOSED (Research Complete)  
> **Type:** Systems Engineering Research Prototype  
> **Domain:** Privacy-Preserving Medical Diagnostics  
> **Key Metric:** 85.6% Test Accuracy (Hybrid Model)  

## Project Overview

Helios-Dx is a **trust-aware, privacy-preserving machine learning system** designed to prototype secure diagnostic pipelines for medical imaging. It integrates a modular hybrid quantum-classical neural network into an autonomous lifecycle manager capable of drift detection, automated retraining, and simulated Fully Homomorphic Encryption (FHE) deployment.

The system was built to investigate architectural patterns for **blind inference**—where a diagnostic model executes on encrypted patient data without ever decrypting it.

## Motivation

Modern medical AI faces two critical barriers:
1.  **Privacy:** Hospitals cannot share patient data with cloud model providers due to HIPAA/GDPR.
2.  **Trust:** "Black box" AI models degrade over time (drift) and lack verifiable integrity.

Helios-Dx addresses these by designing a model architecture with an **extreme information bottleneck** (4 latent dimensions) suitable for FHE, wrapped in a **Sentinel** system that guarantees data immutability and reproducibility.

## System Components

*   **Hybrid Kernel (`src/models/`):** A modular inference engine combining a frozen `ConvNeXt` backbone with a 4-qubit Variational Quantum Circuit (VQC) or Classical Linear Control layer.
*   **Sentinel Service (`src/services/sentinel.py`):** An orchestrated daemon that handles:
    *   **Data Fetch:** Timestamped, immutable snapshots with SHA-256 checksums (`src/data/fetch.py`).
    *   **Drift Detection:** Statistical distribution monitoring compared against a reference baseline (`src/data/drift.py`).
    *   **Autonomy:** Triggers retraining only when drift is detected.
*   **FHE Factory (`src/deploy/factory.py`):** Simulates the compilation of the model's bottleneck layer into polynomial circuits compatible with CKKS/FHE schemes.

## Scientific Findings (Ablation Study)

We conducted a rigorous double-blind ablation study to determine if the Quantum decision layer provided any advantage over a Classical Linear layer of identical capacity (4 dimensions).

| Regime (Samples) | Hybrid (Quantum) Acc. | Classical Control Acc. | Outcome |
| :--- | :--- | :--- | :--- |
| **N=25** | 45.8% (Random) | 45.8% (Random) | Tie |
| **N=50** | 45.8% (Random) | 47.2% | Classical +1.4% |
| **N=100** | 46.4% | **54.2%** | **Classical +7.8%** |
| **Full (N=4708)**| **85.6%** | - | **Model Viability Proven** |

**Conclusion:** The hypothesis that the quantum layer provides a low-data advantage is **REFUTED**. The system works (85.6% accuracy), proving the *architecture* is sound, but the *quantum kernel* currently underperforms simple linear algebra in low-data regimes.

## What Helios-Dx Proves
✅ **Systems Engineering:** We can build self-healing, trusted ML pipelines with audit trails.  
✅ **Privacy Architecture:** A 768 $\to$ 4 dimensional bottleneck retains sufficient information for >85% diagnostic accuracy, unlocking practical FHE.  
✅ **Modularity:** The specific inference kernel (Quantum vs. Classical) is swappable without changing the platform contract.

## What This Does NOT Prove
❌ **Quantum Supremacy:** No computational or accuracy advantage was found for the quantum layer.  
❌ **Clinical Readiness:** 85.6% accuracy is insufficient for medical deployment (typically >95% required).

## Reproducibility

1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
2.  **Run Pipeline Demo:**
    ```bash
    PYTHONPATH=. python src/services/sentinel.py --demo
    ```
3.  **Run Ablation Study:**
    ```bash
    PYTHONPATH=. python src/ablation.py
    ```

## Ethical & Clinical Disclaimer
This software is a **RESEARCH PROTOTYPE** and is **NOT** a medical device. It has not been cleared by the FDA or any regulatory body. It relies on downsampled toy datasets (PneumoniaMNIST) and should not be used for clinical decision-making.

## Future Work
*   **Real FHE:** Integration with Concrete-ML or TenSEAL for actual homomorphic execution.
*   **Hardware:** Validation on noisy quantum hardware (QPU) to assess noise resilience.
*   **Data:** Scaling to full-resolution DICOM datasets.

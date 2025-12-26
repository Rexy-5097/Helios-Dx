# Helios-Dx: Research Verification Freeze
**Version:** v1.0 (Frozen)
**Freeze Date:** 2025-12-26
**Principal Investigator:** Research Engineer (Agentic Mode)

> **PRIMARY DIRECTIVE:** No further experiments, model training, or hyperparameter tuning will be conducted on this version. The codebase `src/` and dataset snapshots `data/raw/` are considered immutable for the purpose of reproducing the reported results.

## 1. Artifact Integrity
To ensure rigorous reproducibility, the following artifacts define the "Freeze State":

| Artifact | Location | Content Hash / Identifier |
| :--- | :--- | :--- |
| **Codebase** | `src/` | *Git Commit SHA (see repo)* |
| **Ablation Results** | `results/ablation_results.json` | Final output of `src/ablation.py` (N=25/50/100) |
| **Full Campaign** | `checkpoints/epoch=49-step=14750.ckpt` | Weights from the 85.6% accuracy run |
| **Dataset Snapshot** | `data/raw/2025-12-25/` | PneumoniaMNIST (Deterministic Download) |

## 2. Reproducibility Guarantee
We guarantee that running the following commands on a standard Linux/Mac machine with Python 3.10+ and the locked `requirements.txt` will reproduce the statistical findings within a margin of error defined by the Random Seeds [42, 43, 44].

### What WILL Reproduce:
*   **Data Ingestion:** `src/data/fetch.py` handles deterministic transforms (Resize/Norm).
*   **Model Architecture:** `ConvNeXt` backbone weights are frozen from `torchvision`.
*   **Ablation Statistics:** The Null Result for Quantum Advantage (N=25/50/100) will remain consistent due to seed fixing in `src/ablation.py`.

### What Will NOT Reproduce (External Factors):
*   **Training Time:** Depends on CPU/GPU hardware.
*   **FHE Simulation:** The `factory.py` compilation is a mock step; it produces a hash but does not generate a run-able CKKS circuit (requires Concrete-ML integration).

## 3. Final Status
*   **Engineering Validation:** PASS (System functions as designed).
*   **Scientific Hypothesis:** REJECTED (No quantum advantage found).
*   **Project State:** CLOSED.

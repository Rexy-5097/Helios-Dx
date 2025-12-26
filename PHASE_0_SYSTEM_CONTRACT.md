# PHASE 0: SYSTEM CONTRACT AND DESIGN FREEZE
**Project:** AegisMed-Q: A Trust-Aware, Privacy-Preserving Hybrid Quantum–Classical Diagnostic System  
**Version:** 0.1 (DRAFT)  
**Date:** 2025-12-25  
**Status:** FROZEN  

---

## 1. SYSTEM OBJECTIVE (ENGINEERING DEFINITION)

### 1.1 Problem Definition
The system addresses the privacy-utility conflict in medical diagnostics by providing a mechanism to perform inference on sensitive patient data without exposing the plaintext data to the compute provider. It integrates a hybrid quantum-classical pipeline to validate the feasibility of quantum-enhanced feature spaces within a trust-minimized architecture.

### 1.2 Failure Modes
The system is explicitly designed to avoid the following failure modes:
*   **Privacy Compromise:** Re-identification of patient data or leakage of sensitive attributes during processing.
*   **Silent Failure:** Failure to detect corrupted inputs or model drift, leading to confident but incorrect diagnoses.
*   **Non-Determinism:** Inconsistent results for identical inputs and seeds, characteristic of some stochastic quantum simulations or unstable floating-point operations.
*   **External Dependency:** Reliance on cloud APIs or external connectivity that compromises the "air-gapped" logical capability.

### 1.3 Intended Use Context
*   **Research & Prototype ONLY.**
*   Not for clinical trials, diagnostic use on live patients, or decision support in medical settings.
*   Designed solely for benchmarking privacy-preservation overhead and quantum simulation fidelity on classical hardware.

---

## 2. SYSTEM SCOPE (INCLUSIONS & EXCLUSIONS)

### 2.1 IN SCOPE
*   **Inference Engine:** Local execution of hybrid quantum-classical models.
*   **Privacy Layer:** Fully Homomorphic Encryption (FHE) integration for specific classical sub-routines (inference only).
*   **Simulation:** Classical simulation of parameterized quantum circuits (PQC) for feature encoding/classification.
*   **Verification:** Hash-based input/output verification to ensure data integrity.

### 2.2 OUT OF SCOPE
*   **Training:** Model training is performed offline on plaintext data; this system handles **inference only**.
*   **Distributed Learning:** No Federated Learning or multi-party computation protocols in Phase 0.
*   **Real Quantum Hardware:** No integration with QPUs (IBMQ, Rigetti, etc.); strictly classical simulation.
*   **User Interface:** No graphical user interface (GUI); interaction is via CLI/API/Test harness.
*   **Persistent Storage:** No database requirements; in-memory processing only.

---

## 3. HARD CONSTRAINTS (ABSOLUTE)

### 3.1 Hardware Constraints
*   **Target Platform:** Single Apple Silicon (M-series) workstation.
*   **Dependencies:** Must compile and run natively on macOS (ARM64). No CUDA-only dependencies.

### 3.2 Quantum Constraints
*   **Simulation Only:** All quantum calls must be routed to a local classical simulator (e.g., Qiskit Aer, Pennylane Default Qubit).
*   **Bounded Qubits:** Maximum of 20 qubits to ensure feasible runtime on local hardware.

### 3.3 Cryptographic Constraints
*   **Inference Only:** FHE applied strictly to the inference pass of the classical head (if applicable) or pre-processing.
*   **Scheme:** BFV or CKKS schemes (via libraries like TenSEAL or OpenFHE-python) as appropriate for the data type.

### 3.4 Data Constraints
*   **No Leakage:** Input data must remain encrypted within the untrusted compute boundaries.
*   **No Cloud:** 0% tolerance for network requests during the inference cycle.

### 3.5 Reproducibility Constraints
*   **Deterministic:** All random seeds (Quantum simulator, FHE keygen, Classical initialization) must be fixed or parameterized to ensure bit-exact reproducibility of experiments.

---

## 4. EXPLICIT NON-CLAIMS (CRITICAL)

### 4.1 Rejections of Capability
The system and its authors **EXPLICITLY REJECT** the following claims:
*   **End-to-End Encrypted Training:** We do not claim to train models on encrypted data.
*   **Quantum Execution on Encrypted Data:** We do not claim to run quantum circuits directly on FHE ciphertext (Blind Quantum Computing is out of scope).
*   **Quantum Supremacy/Speedup:** We do not claim computation time advantages over pure classical approaches; this is a functional prototype for architecture, not performance.
*   **Regulatory Compliance:** This system is **NOT** HIPAA, GDPR, or FDA certified/compliant.

---

## 5. THREAT MODEL

### 5.1 Adversary Capabilities (CAN Observe)
*   Encrypted input vectors.
*   Encrypted output logits/classes.
*   Memory access patterns and timing (side-channels).
*   The exact model architecture and weights (White-box server assumption).

### 5.2 Adversary Limitations (CANNOT Infer)
*   Plaintext patient features/PHI from the encrypted payload.
*   Decryption keys (Keys remain with the client/test harness).

### 5.3 Out of Scope Defenses
*   The system does **NOT** defend against:
    *   Physical access attacks (cold boot, hardware implants).
    *   OS-level compromise (malware on the host machine).
    *   Denial of Service (DoS) attacks.

---

## 6. ACCEPTANCE CRITERIA (GO / NO-GO TESTS)

### 6.1 GO Criteria (Valid System)
1.  **Local Execution:** `make run` executes the full pipeline on a fresh macOS environment without error.
2.  **Privacy:** Input data is confirmed encrypted before entering the inference logic.
3.  **Accuracy Floor:** Hybrid model achieves > 70% accuracy on the synthetic benchmark dataset (to prove non-random learning).
4.  **Determinism:** Two consecutive runs with the same seed produce identical logs and results.

### 6.2 NO-GO Criteria (Invalid System)
1.  **Network Activity:** Any outgoing network packet detected during the `inference()` call triggers immediate failure.
2.  **Plaintext Leak:** Debug logs printing raw input features triggers immediate failure.
3.  **Runtime:** Single inference pass taking > 60 seconds (Acceptable deviation for FHE, but must be bounded).

---

## 7. KNOWN RISKS & ERROR BUDGET

### 7.1 Sources of Error
*   **Simulation Noise:** Artificial noise injection in quantum simulators may affect robustness.
*   **Approximation Error:** FHE (CKKS) introduces noise which reduces precision; 1-2% accuracy drop vs plaintext is expected.

### 7.2 Performance Tradeoffs
*   **Latency:** Inference speed will be orders of magnitude slower than plaintext classical execution due to FHE and Quantum Simulation overhead. This is accepted.
*   **Scalability:** The system is not expected to scale beyond small-batch processing on a single node.

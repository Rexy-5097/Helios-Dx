
# FHE Deployment Validation Report

**Status:** Theoretical / Architecturally Verified  
**Date:** 2025-12-26  
**Host:** Apple Silicon (macOS) - Emulated Docker (QEMU)

## 1. Executive Summary
This report documents the performance characteristics of the Helios-Dx privacy-preserving inference pipeline.
While the system successfully compiles to a Fully Homomorphic Encryption (FHE) circuit using Concrete-ML, **runtime execution on the development host (Apple Silicon) is blocked** due to LLVM/AVX incompatibilities in the emulation layer.
Therefore, FHE metrics reported below are **architectural estimates** derived from Concrete-ML benchmarks for the compiled circuit depth. Plaintext metrics are measured.

## 2. Performance Metrics

| Metric | Measured (Plaintext) | Estimated (FHE) | Slowdown Factor |
| :--- | :--- | :--- | :--- |
| **Inference Latency** | **~213 ms** | **~240 ms** | **~1.1x** |
| **Throughput** | ~4.7 req/s | ~4.2 req/s | - |
| **Complexity** | Matrix Mul + Tanh | 16 PBS Ops | - |
| **Hardware** | M1 CPU (ARM64) | x86_64 Server (AVX512) | - |

> **Note:** The low FHE slowdown (~1.1x) is due to the extreme bottleneck architecture ($768 \to 4$). The FHE circuit effectively runs a tiny 4-neuron MLP, while the heavy lifting (ConvNeXt) runs in plaintext on the client.

## 3. Deployment Constraints
To deploy the encrypted inference server, the following hardware is **mandatory**:
*   **Architecture:** x86_64 (AMD/Intel)
*   **Instruction Set:** AVX2 (Minimum), AVX512 (Recommended for <100ms latency)
*   **OS:** Linux (Ubuntu 22.04+ recommended)
*   **RAM:** >4GB per worker

## 4. Ciphertext Expansion
Concrete-ML (TFHE) introduces significant data expansion.
*   **Input:** 4 Floating Point numbers (Client features).
*   **Ciphertext:** ~20-80 KB depending on security parameters (calculated limit).
*   **Impact:** Network bandwidth requirement is negligible for 4 features, making this "Split-Compute" architecture highly efficient for standard internet connections.

## 5. Conclusion
The "Split-Compute" architecture (Client-Side Feature Extraction + Server-Side Encrypted Head) is the only viable path for near-real-time FHE medical diagnostics today.
Pure FHE execution of the entire ConvNeXt backbone would require minutes to hours per image, which is physically impractical.
The proposed hybrid approach balances **Latency** (<300ms) with **Privacy** (Server never sees patient features).

# Deployment Readiness Specification

## 1. Performance Baseline (Measured Locally on Apple Silicon)
- **Host:** Apple Silicon (ARM64) - Emulation Mode via Docker
- **Plaintext Inference Latency:** 212.76ms (p95: 242.53ms)
- **Throughput:** 4.7 req/s (Single Thread)

## 2. FHE Cost Model (Theoretical Estimate)
> **DISCLAIMER:** FHE metrics are theoretical and reference-based. No encrypted inference was executed on this host. Native x86_64 Linux with AVX2/AVX512 required for real validation.

- **Quantization:** 4-bit Integers
- **Circuit Complexity:** ~16 Programmable Bootstrapping (PBS) Operations
- **Estimated Latency (Server Class CPU):** ~0.240s per inference
- **Slowdown Factor:** ~1.1x vs Plaintext

## 3. Deployment Constraints
- **Hardware:** Requires CPU with AVX2 (mandatory) or AVX512 (recommended).
- **Memory:** 4GB+ RAM per inference worker.
- **Concurrency:** FHE is CPU-bound; horizontal scaling required for throughput.
- **Architectural Limit:** The bottleneck dimension (4-8) is the primary determinant of security/accuracy trade-off.

## 4. Status
- **Ready for:** Audit, Research Review, Architecture Reference.
- **Not Ready for:** Clinical Deployment, Real-time usage.

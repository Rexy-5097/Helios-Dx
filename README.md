
# Helios-Dx

## Overview
Helios-Dx is an industry-hardened, privacy-preserving medical AI system designed
to explore secure inference under real-world cryptographic constraints.

The project integrates:
- Modern CNN backbones
- Extreme-dimensional bottlenecks
- Fully Homomorphic Encryption (FHE)-native model design
- Autonomous data lifecycle management

This repository is a SYSTEMS ENGINEERING artifact, not a product.

---

## What This Project PROVES
- End-to-end construction of a privacy-aware ML system
- Viability of extreme feature compression (768 → 4) for medical imaging
- Practical separation of plaintext and encrypted computation
- Honest evaluation of cryptographic cost vs usability
- Industry-grade handling of hardware and deployment constraints

---

## What This Project DOES NOT CLAIM
- No quantum advantage
- No clinical readiness
- No regulatory compliance
- No real-time encrypted CNN execution
- No benchmark inflation or simulated security claims

---

## Architecture Summary
- **Plaintext:** ConvNeXt backbone (feature extraction)
- **Secure Boundary:** 4-dimensional bottleneck
- **Encrypted Domain:** Linear / polynomial head (FHE-compatible)
- **Encryption Framework:** Concrete-ML (Zama)
- **Deployment:** Dockerized, host-mounted, reproducible

---

## Deployment Reality
FHE compilation and encrypted inference REQUIRE:
- Native Linux x86_64
- AVX2 / AVX512 CPU support

Apple Silicon systems cannot execute Concrete-ML FHE compilation due to
LLVM/QEMU incompatibility. This is a hardware limitation, not a software defect.

---

## Project Status
**STATUS: CLOSED**

This repository is complete.
No further development is planned.
All results are documented honestly with clear scope boundaries.

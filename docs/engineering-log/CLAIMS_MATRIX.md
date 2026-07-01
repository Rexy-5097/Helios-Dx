# Helios-Dx: Claims vs. Evidence Matrix

This matrix objectively maps the project's claims to empirical evidence, serving as the "Defensive Backbone" for review.

| Claim | Status | Evidence | Context |
| :--- | :--- | :--- | :--- |
| **"System is capable of autonomous drift detection."** | **SUPPORTED** | `src/services/sentinel.py` successfully detects statistical shifts in `src/data/drift.py` and triggers retraining. | Validated in Phase 4 (Sentinel Demo). |
| **"Hybrid Quantum model outperforms Classical at N=25."** | **NOT SUPPORTED** | `src/ablation.py` results show identical random performance (45.8%) for both models. | Variational Quantum Circuits (VQC) failed to learn faster than linear layers. |
| **"4-Dimension Bottleneck retains diagnostic signal."** | **SUPPORTED**| Full Training Campaign (N=4708) achieved **85.58% Test Accuracy**. | Compressing 768 dims $\to$ 4 dims is viable for this task. |
| **"Architecture is FHE-Compatible."** | **SUPPORTED (Architecturally)** | The critical path is `Linear(768->4) -> Tanh -> Kernel`. This is mathematically FHE-friendly. | Actual FHE execution was simulated via `factory.py`. |
| **"Quantum Layer acts as a secure key."** | **PARTIALLY SUPPORTED**| The PQC rotations are hard to reverse-engineer without the parameters, but this was not cryptographically proven. | Theoretical claim only. |
| **"Clinical Readiness."** | **OUT OF SCOPE** | Accuracy (85%) < Clinical Threshold (95%+). | Project focus was Systems/Privacy, not SOTA accuracy. |

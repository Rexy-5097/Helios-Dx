# Portfolio Positioning

## 1. Resume Bullet (Technical)
> **Designed and engineered an autonomous, privacy-preserving ML pipeline (Helios-Dx) integrating PyTorch, PennyLane, and Drift Detection; proved viability of extreme feature compression (768 $\to$ 4 dims) for FHE-compatible inference while scientifically refuting quantum advantage claims via rigorous ablation testing.**

## 2. Research Description (Academy/Labs)
> "In Helios-Dx, I investigated the trade-offs between privacy-preserving architectures and model learnability. I constructed a hybrid system that bottlenecks neural representations into a low-dimensional latent space (4 dims) suitable for Homomorphic Encryption. Using this testbed, I conducted a controlled study comparing Variational Quantum Circuits against Classical Linear Kernels in low-data regimes. The findings demonstrated that despite theoretical expressivity arguments, classical linear layers offer superior optimization landscapes for transfer learning tasks on medical imaging, achieving 85% accuracy with greater stability than their quantum counterparts."

## 3. Systems Engineering Description (Industry/SRE)
> "I built 'Helios-Dx', a robust ML Operations prototype designed for high-compliance medical environments. The system features a self-healing lifecycle manager ('Sentinel') that enforces data immutability through SHA-256 snapshotting and automatically triggers retraining upon statistical drift detection. The architecture decouples the inference kernel from the data pipeline, allowing for modular upgrades. I implemented the entire stack—model, data ingestion, and orchestration logic—ensuring strict reproducibility and auditability, which are critical for regulated deployment."

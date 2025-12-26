# Helios-Dx: Interview & Defense Script

## 1. 60-Second Elevator Pitch
"Helios-Dx is a privacy-preserving ML system designed to solve the 'trust gap' in medical diagnostics. Hospitals need to run AI on sensitive patient data without exposing it to cloud providers. I built a prototype that solves this by combining an autonomous lifecycle manager with a specialized 'bottleneck' neural network. The key innovation is compressing high-dimensional medical images into just 4 encrypted scalars, which allows us to perform inference using fully homomorphic encryption. While my research showed that quantum kernels don't currently outperform classical ones in this specific setup, the *infrastructure* successfully proves we can build secure, self-healing medical AI pipelines that are verifiable and modular."

---

## 2. 5-Minute Technical Walkthrough

**"I'd like to walk you through the system in three layers: The Lifecycle, The Privacy Architecture, and The Research Findings."**

**A. The Lifecycle (Sentinel)**
"First, I couldn't just build a model; I had to build a system. I wrote a daemon called Sentinel that manages data immutability. It fetches datasets, hashes them for integrity, and detects statistical drift. If the data drifts, it triggers a retraining job automatically. This ensures the model in production matches the reality of the data without human intervention."

**B. The Privacy Architecture (Bottleneck)**
"The hardest engineering challenge was FHE. Homomorphic encryption is incredibly slow if you have thousands of parameters. So, I froze a standard ConvNeXt backbone to extract features, and then forced all that information through a massive 768-to-4 bottleneck using a Tanh activation. This means we only need to encrypt 4 numbers to get a prediction. It’s a trade-off: we lose some information, but we gain the ability to run privacy-preserving inference in milliseconds rather than hours."

**C. The Research (Quantum vs. Classical)**
"Finally, I used this testbed to scientifically test a hypothesis: Can a Quantum Neural Network learn better on those 4 features than a classical one? I ran a rigorous ablation study at N=25, 50, and 100 samples. The result was a null result—the quantum layer did not outperform the classical baseline. This was a crucial finding because it saved us from over-engineering the final solution. We kept the privacy architecture but can confidently ship with a classical kernel for now."

---

## 3. Q&A Defense

**Q: "Why did you use quantum at all? Sounds like hype."**
**A:** "It wasn't hype; it was a specific hypothesis about feature spaces. Quantum Hilbert spaces are exponentially large, and the theory suggests they can separate data classes in low dimensions better than linear planes. Since I was forced to bottleneck the data to just 4 dimensions for FHE reasons, I needed the most expressive classifier possible for those 4 dimensions. Testing VQCs was a logical engineering decision to maximize utility under extreme constraints."

**Q: "Why did quantum underperform?"**
**A:** "Two reasons: Optimization landscapes and Inductive Bias. Variational Quantum Circuits have 'barren plateaus'—flat gradients—that make them hard to train with standard optimizers like Adam. A simple Classical Linear layer is convex and easy to optimize. In a low-data regime, the 'easier to train' model won simply because it converged reliably."

**Q: "Why is this project still valuable if the quantum part failed?"**
**A:** "The value isn't in the quantum kernel; it's in the **infrastructure**. I built a system that allows you to swap the inference engine without breaking security compliance. Today, the best engine is Classical. Tomorrow, if faulty-tolerant quantum hardware arrives, Helios-Dx can host it immediately because the interface contracts and FHE pipelines are already built."

**Q: "What would you do next?"**
**A:** "I would focus on the FHE layer. Right now, I simulate the compilation. I would integrate **Concrete-ML** to generate actual TFHE circuits. This would move the project from 'System Prototype' to 'Deployment Candidate', allowing us to actually run a prediction on encrypted data in a demo."

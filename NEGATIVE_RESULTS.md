# Negative Results Statement: Quantum Advantage in Low-Data Regimes

## 1. The Result
We hypothesized that a Parameterized Quantum Circuit (PQC) acting as a classification kernel would exhibit a "trainability advantage" over a classical linear layer when training data is extremely scarce (N=25, 50, 100 samples).

**The Result was NULL.**
*   At N=25, both models failed to learn (random guessing).
*   At N=100, the Classical Control model ($54.2\%$ acc) **outperformed** the Quantum model ($46.4\%$ acc).

## 2. Analysis: Why did it fail?
This is not a software bug (gradients were verified in `tests/test_model.py`). It is a reflection of the optimization landscape:

*   **Barren Plateaus:** VQCs are known to suffer from vanishing gradients in their optimization landscape, making them harder to train with standard optimizers (Adam) than convex linear surfaces.
*   **Expressivity vs. Learnability:** While the Hilbert space is vast, searching it requires more samples to establish a descent direction than a simple linear hyperplane.
*   **Inductive Bias:** For the specific features extracted by `ConvNeXt` (visual semantics), a linear separation (Classical) appears to be a stronger inductive bias than the rotation-based entanglement of the chosen ansatz.

## 3. Value of the Negative Result
Publishing this negative result is crucial for two reasons:
1.  **Engineering Efficiency:** It saved the project from purely speculative complexity. We proved that for *this specific architecture*, a classical kernel is superior, allowing us to simplify the production pipeline.
2.  **Scientific Honesty:** In an industry rife with "Quantum Hype," reporting that a simple linear layer beat a quantum circuit adds credibility to the project's rigorous evaluation methodology.

## 4. Path Forward
To potentially reverse this finding, future work would need to:
*   Use **Geometrically Enforced Ansatzes** (e.g., Equivariant QNNs).
*   Test on **Quantum-Native Data** rather than classical images.
*   Employ specialized **Quantum Natural Gradient** optimizers.

# Noise Resilience Experiment Report

**Dataset:** PneumoniaMNIST
**Models:** Matched Capacity (Classical: 20 -> 20 params, Quantum: 24 -> 24 params)

## Results Table
| Noise_Level | Model | Accuracy_Mean | Accuracy_Std | Drop_From_Baseline |
|---|---|---|---|---|
| 0.0 | Classical | 0.8413 | 0.0000 | 0.0000 |
| 0.0 | Quantum | 0.8478 | 0.0000 | 0.0000 |
| 0.001 | Classical | 0.8413 | 0.0000 | 0.0000 |
| 0.001 | Quantum | 0.8478 | 0.0000 | 0.0000 |
| 0.005 | Classical | 0.8413 | 0.0000 | 0.0000 |
| 0.005 | Quantum | 0.8478 | 0.0000 | 0.0000 |
| 0.01 | Classical | 0.8408 | 0.0008 | 0.0005 |
| 0.01 | Quantum | 0.8478 | 0.0000 | 0.0000 |
| 0.05 | Classical | 0.8397 | 0.0026 | 0.0016 |
| 0.05 | Quantum | 0.8413 | 0.0000 | 0.0064 |


## Conclusion
**Verdict:** Null Result: Both models degrade similarly.
- Classical Max Drop: 0.16%
- Quantum Max Drop: 0.64%


**Disclaimer:** Simulation only. 'default.mixed' device used.
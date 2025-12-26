
import pandas as pd
import matplotlib.pyplot as plt
import os

def generate_report():
    print("Regenerating Report from CSV...")
    if not os.path.exists("noise_resilience.csv"):
        print("Error: noise_resilience.csv not found.")
        return

    df = pd.read_csv("noise_resilience.csv")
    
    # 5. Plot
    plt.figure(figsize=(10, 6))
    
    # Filter
    c_df = df[df["Model"] == "Classical"]
    q_df = df[df["Model"] == "Quantum"]
    
    plt.errorbar(c_df["Noise_Level"], c_df["Accuracy_Mean"], yerr=c_df["Accuracy_Std"], label="Classical (Weight Jitter)", marker='o', capsize=5)
    plt.errorbar(q_df["Noise_Level"], q_df["Accuracy_Mean"], yerr=q_df["Accuracy_Std"], label="Quantum (Depolarizing)", marker='s', capsize=5)
    
    plt.xlabel("Noise Level (p / sigma)")
    plt.ylabel("Test Accuracy")
    plt.title("Noise Resilience: Classical vs Quantum (PneumoniaMNIST)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("noise_resilience.png")
    print("Saved noise_resilience.png")
    
    # Create Report
    with open("NOISE_RESILIENCE_REPORT.md", "w") as f:
        f.write("# Noise Resilience Experiment Report\n\n")
        f.write(f"**Dataset:** PneumoniaMNIST\n")
        f.write(f"**Models:** Matched Capacity (Classical: 20 -> 20 params, Quantum: 24 -> 24 params)\n\n")
        f.write("## Results Table\n")
        # Manual markdown table vs tabulate
        f.write("| Noise_Level | Model | Accuracy_Mean | Accuracy_Std | Drop_From_Baseline |\n")
        f.write("|---|---|---|---|---|\n")
        for _, row in df.iterrows():
            f.write(f"| {row['Noise_Level']} | {row['Model']} | {row['Accuracy_Mean']:.4f} | {row['Accuracy_Std']:.4f} | {row['Drop_From_Baseline']:.4f} |\n")
            
        f.write("\n\n## Conclusion\n")
        
        # Analyze simple trend
        c_max_drop = c_df.iloc[-1]["Drop_From_Baseline"]
        q_max_drop = q_df.iloc[-1]["Drop_From_Baseline"]
        
        if abs(c_max_drop - q_max_drop) < 0.02:
            verdict = "Null Result: Both models degrade similarly."
        elif c_max_drop > q_max_drop:
            verdict = "Positive Result: Quantum model demonstrates higher resilience (lower drop)."
        else:
            verdict = "Negative Result: Quantum model degrades faster than classical control."
            
        f.write(f"**Verdict:** {verdict}\n")
        f.write("- Classical Max Drop: {:.2%}\n".format(c_max_drop))
        f.write("- Quantum Max Drop: {:.2%}\n".format(q_max_drop))
        f.write("\n\n**Disclaimer:** Simulation only. 'default.mixed' device used.")
        
    print("Saved NOISE_RESILIENCE_REPORT.md")

if __name__ == "__main__":
    generate_report()

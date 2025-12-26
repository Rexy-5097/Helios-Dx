
import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from src.models.hybrid_noisy import ClassicalNoisyModel, QuantumNoisyModel
from src.data.universal import UniversalMedMNISTDataModule

# Configuration
NOISE_LEVELS = [0.0, 0.001, 0.005, 0.01, 0.05]
SEEDS = 3
EPOCHS = 3 # Fast convergence expected with frozen backbone
LR = 1e-3
BATCH_SIZE = 32
CHECKPOINT_DIR = "checkpoints/research_noise"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

def train_model(model, train_loader, val_loader, name):
    print(f"--- Training {name} (Noise=0) ---")
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    model.train()
    
    # Train
    for epoch in range(EPOCHS):
        total_loss = 0
        correct = 0
        total = 0
        
        # Limit batches for speed if dataset is huge (PneumoniaMNIST is small enough: ~5k images)
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y.squeeze().long())
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == y.squeeze()).sum().item()
            total += y.size(0)
            
        print(f"Epoch {epoch+1}: Loss {total_loss/len(train_loader):.4f}, Acc {correct/total:.4f}")
        
    # Validation
    model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for x, y in val_loader:
            logits = model(x)
            preds = logits.argmax(dim=1)
            val_correct += (preds == y.squeeze()).sum().item()
            val_total += y.size(0)
            
    val_acc = val_correct / val_total
    print(f"Val Acc: {val_acc:.4f}")
    
    path = os.path.join(CHECKPOINT_DIR, f"{name}.pth")
    torch.save(model.state_dict(), path)
    print(f"Saved {name} to {path}\n")
    return path

def evaluate_noise(model_cls, weights_path, test_loader, noise_levels):
    results = {}
    
    # Load weights once to ensure we start from same baseline
    baseline_state = torch.load(weights_path)
    
    for noise in noise_levels:
        run_accs = []
        for seed in range(SEEDS):
            # Seed for noise reproducibility
            torch.manual_seed(seed + int(noise*1000))
            np.random.seed(seed)
            
            # Instantiate model WITH noise level
            model = model_cls(noise_level=noise)
            model.load_state_dict(baseline_state)
            model.eval()
            
            correct = 0
            total = 0
            with torch.no_grad():
                for x, y in test_loader:
                    # noise is applied in forward()
                    logits = model(x)
                    preds = logits.argmax(dim=1)
                    correct += (preds == y.squeeze()).sum().item()
                    total += y.size(0)
            
            acc = correct / total
            run_accs.append(acc)
            
        results[noise] = {
            "mean": np.mean(run_accs),
            "std": np.std(run_accs),
            "runs": run_accs
        }
        print(f"Noise {noise}: {np.mean(run_accs):.4f} +/- {np.std(run_accs):.4f}")
        
    return results

def main():
    # 1. Data
    print("Loading Data (PneumoniaMNIST)...")
    dm = UniversalMedMNISTDataModule(data_flag='pneumoniamnist', batch_size=BATCH_SIZE)
    dm.setup()
    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()
    test_loader = dm.test_dataloader()
    
    # 2. Train Baselines (if not exists)
    class_path = os.path.join(CHECKPOINT_DIR, "classical.pth")
    quant_path = os.path.join(CHECKPOINT_DIR, "quantum.pth")
    
    if not os.path.exists(class_path):
        c_model = ClassicalNoisyModel(noise_level=0.0)
        train_model(c_model, train_loader, val_loader, "classical")
    else:
        print("Found Classical Baseline.")
        
    if not os.path.exists(quant_path):
        q_model = QuantumNoisyModel(noise_level=0.0)
        train_model(q_model, train_loader, val_loader, "quantum")
    else:
        print("Found Quantum Baseline.")
        
    # 3. Run Sweep
    print("\n--- Running Noise Sweep ---")
    print("Evaluating Classical Model...")
    class_res = evaluate_noise(ClassicalNoisyModel, class_path, test_loader, NOISE_LEVELS)
    
    print("\nEvaluating Quantum Model...")
    quant_res = evaluate_noise(QuantumNoisyModel, quant_path, test_loader, NOISE_LEVELS)
    
    # 4. Compile Results
    rows = []
    print("\n--- Results Summary ---")
    for lvl in NOISE_LEVELS:
        c_mean = class_res[lvl]["mean"]
        q_mean = quant_res[lvl]["mean"]
        c_base = class_res[0.0]["mean"]
        q_base = quant_res[0.0]["mean"]
        
        c_drop = c_base - c_mean
        q_drop = q_base - q_mean
        delta = q_drop - c_drop # (Quantum drop) - (Classical drop). Positive = Quantum degrades faster. Negative = Quantum robust.
        
        print(f"Noise {lvl}: C_Drop={c_drop:.4f}, Q_Drop={q_drop:.4f}, Delta={delta:.4f}")
        
        rows.append({
            "Noise_Level": lvl,
            "Model": "Classical",
            "Accuracy_Mean": c_mean,
            "Accuracy_Std": class_res[lvl]["std"],
            "Drop_From_Baseline": c_drop
        })
        rows.append({
            "Noise_Level": lvl,
            "Model": "Quantum",
            "Accuracy_Mean": q_mean,
            "Accuracy_Std": quant_res[lvl]["std"],
            "Drop_From_Baseline": q_drop
        })
        
    df = pd.DataFrame(rows)
    df.to_csv("noise_resilience.csv", index=False)
    print("Saved noise_resilience.csv")
    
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
        f.write(f"**Models:** Matched Capacity (Classical: {20+10} params, Quantum: {24+10} params)\n\n")
        f.write("## Results Table\n")
        f.write(df.to_markdown(index=False))
        f.write("\n\n## Conclusion\n")
        
        # Analyze simple trend
        # Grab max noise drop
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

if __name__ == "__main__":
    main()

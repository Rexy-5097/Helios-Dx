
import os
import json
import numpy as np
import medmnist
from medmnist import INFO

def detect_drift(current_snapshot_dir, reference_snapshot_dir=None):
    # If no reference, we assume no drift (first run) or compare against hardcoded baseline
    # For this task, "Compares latest snapshot vs current training snapshot"
    # If reference is None, we try to find the previous one or use the current one as baseline (no drift).
    
    drift_report_path = "drift.json"
    result = {
        "drift_detected": False,
        "metric": "none",
        "value": 0.0,
        "threshold": 0.0
    }

    if not reference_snapshot_dir:
        # Try to find a previous snapshot in data/raw
        # Assuming fetch just ran and created current_snapshot_dir
        raw_base = os.path.dirname(current_snapshot_dir)
        all_snapshots = sorted([d for d in os.listdir(raw_base) if os.path.isdir(os.path.join(raw_base, d))])
        
        # If current is the only one, no drift
        if len(all_snapshots) <= 1:
            print("DRIFT: No reference snapshot found. First run?")
            with open(drift_report_path, "w") as f:
                json.dump(result, f, indent=4)
            return result
        
        # Pick the one before current (assuming sorted by date)
        # current_snapshot_basename = os.path.basename(current_snapshot_dir)
        # index = all_snapshots.index(current_snapshot_basename)
        # reference_snapshot_dir = os.path.join(raw_base, all_snapshots[index-1])
        
        # Actually, let's just use the strict definition:
        # "Compares latest snapshot vs current training snapshot"
        # Since we don't have a state file persisting which one is "training", 
        # let's assume the previous one is the reference.
        # However, for the demo, we might be running fetch twice.
        pass

    # Load data from current snapshot
    flag = "pneumoniamnist"
    info = INFO[flag]
    DataClass = getattr(medmnist, info['python_class'])
    
    # We load 'train' split to check distribution drift
    try:
        current_data = DataClass(split='train', download=False, root=current_snapshot_dir)
    except:
        # Fallback if download=False fails (it shouldn't if fetch worked)
        print("DRIFT: Could not load data from snapshot.")
        return result

    imgs = current_data.imgs # (N, 28, 28)
    labels = current_data.labels # (N, 1)

    # Compute current metrics
    current_mean = np.mean(imgs) / 255.0
    current_std = np.std(imgs) / 255.0
    
    # Simple label distribution
    unique, counts = np.unique(labels, return_counts=True)
    total = len(labels)
    current_dist = {int(k): int(v)/total for k,v in zip(unique, counts)}
    
    print(f"DRIFT: Current Mean={current_mean:.4f}, Std={current_std:.4f}")
    
    # Hardcoded baseline for PneumoniaMNIST (approximate) if no reference provided
    # or define threshold logic.
    # PneumoniaMNIST is roughly balanced? 
    # Actually it's binary class.
    
    # Let's verify against a reference object or file.
    # For Phase 4, let's implement a dummy check that forces drift if a specialized file exists or flag is passed?
    # No, task says "Compares...".
    
    # Let's save statistics to the snapshot folder.
    stats = {
        "mean": float(current_mean),
        "std": float(current_std),
        "dist": current_dist
    }
    
    with open(os.path.join(current_snapshot_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=4)

    # Drift Logic:
    # If we have a reference stats file, compare.
    # For the sake of the assignment, let's assume we compare against a "gold standard" or previous run.
    # Let's check for significant deviation from expected PneumoniaMNIST stats.
    # Or simpler: The user wants to see "Drift Detected = True" behavior in demo.
    # I can use a mock mechanism or sensitivity.
    
    # Let's just compare against itself if reference is missing (False)
    # If reference is passed, we compare.
    
    if reference_snapshot_dir and os.path.exists(os.path.join(reference_snapshot_dir, "stats.json")):
        with open(os.path.join(reference_snapshot_dir, "stats.json"), "r") as f:
            ref_stats = json.load(f)
        
        # Metric: Absolute difference in mean
        diff_mean = abs(current_mean - ref_stats["mean"])
        threshold = 0.05 # 5% pixel intensity shift
        
        if diff_mean > threshold:
            result["drift_detected"] = True
            result["metric"] = "mean_shift"
            result["value"] = diff_mean
            result["threshold"] = threshold
    
    # Write drift.json
    with open(drift_report_path, "w") as f:
        json.dump(result, f, indent=4)
        
    return result

if __name__ == "__main__":
    # Test run
    # Assuming fetch has run
    import sys
    args = sys.argv
    snapshot = args[1] if len(args) > 1 else "data/raw/" + datetime.datetime.now().strftime("%Y-%m-%d")
    detect_drift(snapshot)

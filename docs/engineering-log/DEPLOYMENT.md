
# Deployment Instructions for Helios-Dx (Industry Hardened)

## Architecture Overview
- **Deployment Strategy:** Dockerized FHE Service (CPU-Only).
- **Platform:** `linux/amd64` (Runs on minimal emulation on Apple Silicon).
- **Base Image:** `python:3.10-slim` (Optimized for size).
- **Data Handling:** ALL data and checkpoints are mounted from host to `outputs/` and `data/` to prevent "No Space Left on Device" errors.

## Prerequisites
1. **Docker / Colima**: 
   - Ensure you raise memory limits (8GB+ recommended for FHE compilation).
   - Disk: 40GB+ recommended (even with optimization, compilation creates temporary artifacts).
   - If using Colima: `colima start --cpu 4 --memory 8 --disk 40`

## Step 1: Build the System
Since we rely on x86_64 wheels for Concrete-ML, we force the platform:

```bash
docker compose build helios-fhe
```
*Note: On Apple Silicon, this may take time due to qemu emulation, but it ensures compatibility.*

## Step 2: Initialize Model (Local)
Create the untrained checkpoint for the compiler to ingest.

```bash
python src/deploy/init_fhe_model.py
```
This saves `checkpoints/fhe_native.ckpt`.

## Step 3: Run FHE Compilation & Benchmark
Run the container. It mounts your local `checkpoints` directory, compiles the model, and runs a benchmark (KeyGen -> Encrypt -> Run -> Decrypt).

```bash
docker compose run helios-fhe
```

## Logs & Results
- **Compilation Output:** `deploy/fhe_artifacts/` (if configured to save).
- **Benchmark Logs:** Printed to console (KeyGen time, Inference Latency, Accuracy Gap).

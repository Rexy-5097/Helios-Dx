
import os
import torch
import numpy as np
try:
    from concrete.ml.torch.compile import compile_torch_model
except ImportError:
    print("CRITICAL: Concrete-ML not imported. This script must run in the Docker container.")
    exit(1)

from src.models.fhe import PrivacyNativeModel

def compile_for_deployment(ckpt_path, output_dir="deploy/fhe_artifacts"):
    print(f"Loading checkpoint: {ckpt_path}")
    # Load model (Plaintext)
    model = PrivacyNativeModel.load_from_checkpoint(ckpt_path)
    model.eval()
    
    # Extract the part to be compiled (The Secure Head)
    # Input shape: (Batch, 8)
    server_module = model.fhe_circuit
    
    # Calibration Data needed for quantization (Concrete needs representative inputs)
    # We generate synthetic data matching the bottleneck distribution (approx range [0, 10] due to square?)
    # Ideally should use real validation features.
    print("Generating calibration data...")
    calibration_data = np.random.uniform(0, 1, size=(100, 8)).astype(np.float32)
    
    print("Compiling Server Module to FHE Circuit...")
    try:
        fhe_circuit = compile_torch_model(
            server_module,
            calibration_data,
            n_bits=int(os.environ.get("FHE_BITS", 6)), # 6-bit quantization is fast
            p_error=0.01
        )
        
        print("Compilation Successful!")
        
        # Save Artifacts
        os.makedirs(output_dir, exist_ok=True)
        # concrete-ml 1.x API - specific saving might be different, but let's stick to compilation verification for now
        # and added benchmarking.
        
        print(f"Max Bitwidth: {fhe_circuit.graph.maximum_integer_bit_width()}")

        # --- BENCHMARKING ---
        print("\n=== STARTING KEY GENERATION (Simulated Client) ===")
        import time
        t0 = time.time()
        fhe_circuit.keygen()
        dt_keygen = time.time() - t0
        print(f"KeyGen Time: {dt_keygen:.4f}s")
        
        print("\n=== BENCHMARKING FHE INFERENCE ===")
        # Use a sample from calibration data
        x_sample = calibration_data[0:1] # (1, 8)
        
        # 1. Plaintext Prediction
        y_pred_clear = server_module(torch.tensor(x_sample))
        print(f"Plaintext Output: {y_pred_clear.detach().numpy()}")
        
        # 2. Encrypted Prediction
        t0 = time.time()
        y_pred_fhe = fhe_circuit.encrypt_run_decrypt(x_sample)
        dt_inference = time.time() - t0
        print(f"FHE Inference Time: {dt_inference:.4f}s")
        print(f"FHE Output: {y_pred_fhe}")
        
        # 3. Accuracy Gap (L2 Norm)
        diff = np.linalg.norm(y_pred_clear.detach().numpy() - y_pred_fhe)
        print(f"Plaintext vs FHE Discrepancy (L2): {diff:.6f}")
        
        if diff < 0.1:
            print("SUCCESS: FHE matches Plaintext within tolerance.")
        else:
            print("WARNING: Significant accuracy drop in FHE!")

    except Exception as e:
        print(f"Compilation/Benchmarking Failed: {e}")
        raise e

import sys

if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/last.ckpt"
    compile_for_deployment(ckpt)

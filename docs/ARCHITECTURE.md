# Helios-Dx System Architecture

## 1. High-Level Architecture

Helios-Dx operates as a linear pipeline orchestrated by a central Sentinel daemon.

```text
[EXTERNAL SOURCE]  --->  [DATA INGESTION]  --->  [DRIFT DETECTION]
(MedMNIST / S3)          (Fetch + Snapshot)      (Statistical Check)
                                                        |
                                                        V
[DEPLOYMENT]       <---  [MODEL FACTORY]   <---  [TRAINING LOOP]
(FHE Artifacts)          (Compile + Sign)        (Hybrid / Classical)
```

## 2. Component Design

### 2.1 Data Layer: Immutable Snapshots
**Goal:** Reproducibility and Integrity.
*   **Mechanism:** `src/data/fetch.py` downloads data into `data/raw/YYYY-MM-DD`.
*   **Integrity:** A SHA-256 checksum is calculated for the entire folder immediately after download. This hash acts as the "Genesis Block" for that day's training run.
*   **Constraint:** The system refuses to overwrite existing snapshots.

### 2.2 Intelligence Layer: The Hybrid Kernel
**Goal:** Modular inference engine amenable to FHE.
*   **Backbone:** `ConvNeXt-Tiny` (Frozen). Extracts high-level features (768 dims).
*   **Bottleneck:** A dense projection layer `Linear(768 -> 4) + Tanh`. This reduces the feature space to 4 scalars bounded in [-1, 1].
    *   *Design Choice:* FHE operations are expensive (ms to seconds per mult). Reducing dimensions to 4 enables feasible real-time privacy.
*   **Kernel (Swappable):**
    *   *Option A (Quantum):* 4-qubit parameterized circuit. Encodes 4 scalars into rotation angles.
    *   *Option B (Classical):* 4x4 Linear matrix.
*   **Result:** The rest of the system treats the "Kernel" as a black box `Module(4 -> 2)`, allowing seamless A/B testing.

### 2.3 Orchestration Layer: The Sentinel
**Goal:** Autonomous operations.
*   **Logic:** `src/services/sentinel.py` runs on a schedule (daily).
*   **Workflow:**
    1.  Call `fetch_data`.
    2.  Call `detect_drift` (compare current pixel distrib vs. reference).
    3.  If drift > threshold OR `force=True`:
        *   Launch `src/train.py` (subprocess).
        *   On success, launch `src/deploy/factory.py`.

### 2.4 Deployment Layer: FHE Factory
**Goal:** Verifiable privacy.
*   **Process:**
    1.  Load best checkpoint (`.ckpt`).
    2.  Extract *only* the classical inference head parameters (after the backbone).
    3.  (Simulated) Compile these params into a generic FHE circuit representation.
    4.  Hash the artifact to link it back to the Training data checksum.

## 3. Design Trade-offs

| Decision | Trade-off | Rationale |
| :--- | :--- | :--- |
| **Frozen Backbone** | Lower Accuracy | **Privacy Safety.** Only the small head is trainable/exposed. The backbone is public/standard. |
| **4-Dim Bottleneck** | Information Loss | **FHE Viability.** Encrypting 768 vectors is too slow. 4 vectors is instant. |
| **Quantum Sim (CPU)**| Slow Training | **Research Validity.** Proves the *concept* without waiting for QPU queues. |

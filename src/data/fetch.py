
import os
import datetime
import hashlib
import json
import medmnist
from medmnist import INFO
import shutil

def calculate_checksum(directory):
    sha256_hash = hashlib.sha256()
    if not os.path.exists(directory):
        return None
    
    # Sort files to ensure determinstic order
    for root, _, files in sorted(os.walk(directory)):
        for names in sorted(files):
            filepath = os.path.join(root, names)
            with open(filepath, "rb") as f:
                # Read and update hash string value in blocks of 4K
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def fetch_data():
    # 1. Setup Snapshot Directory
    today = datetime.datetime.now().strftime("%Y-%m-%d")
    raw_base = "data/raw"
    snapshot_dir = os.path.join(raw_base, today)
    
    if os.path.exists(snapshot_dir):
        print(f"FETCH: Snapshot for {today} already exists. Skipping download.")
        checksum = calculate_checksum(snapshot_dir)
        print(f"FETCH: Checksum: {checksum}")
        return snapshot_dir, checksum

    os.makedirs(snapshot_dir, exist_ok=True)
    
    # 2. Download Data
    # medmnist downloads npz files.
    flag = "pneumoniamnist"
    info = INFO[flag]
    DataClass = getattr(medmnist, info['python_class'])
    
    print(f"FETCH: Downloading {flag} to {snapshot_dir}...")
    
    # We download to the snapshot dir
    # medmnist.dataset checks if file exists, but we want to force distinct snapshots if calling fetch?
    # Actually prompt says "Store snapshot under data/raw/YYYY-MM-DD/".
    # And "NEVER modify existing data".
    
    try:
        DataClass(split='train', download=True, root=snapshot_dir)
        DataClass(split='val', download=True, root=snapshot_dir)
        DataClass(split='test', download=True, root=snapshot_dir)
    except Exception as e:
        print(f"FETCH: Error downloading data: {e}")
        # Clean up partial download
        shutil.rmtree(snapshot_dir)
        raise e

    # 3. Log Size and Checksum
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(snapshot_dir):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            total_size += os.path.getsize(fp)
    
    checksum = calculate_checksum(snapshot_dir)
    
    metadata = {
        "date": today,
        "size_bytes": total_size,
        "checksum_sha256": checksum,
        "dataset": flag
    }
    
    with open(os.path.join(snapshot_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"FETCH: Complete. Stored in {snapshot_dir}")
    print(f"FETCH: Size: {total_size} bytes")
    print(f"FETCH: Checksum: {checksum}")
    
    return snapshot_dir, checksum

if __name__ == "__main__":
    fetch_data()

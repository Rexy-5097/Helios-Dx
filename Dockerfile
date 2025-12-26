
# Switch to standard Python to control dependencies and force CPU-only Torch
FROM --platform=linux/amd64 python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y git build-essential && rm -rf /var/lib/apt/lists/*

# Let pip resolve dependencies dynamically to avoid conflicts between concrete-ml and torchvision
# We use --extra-index-url to allow fetching concrete-ml from PyPI and torch-cpu from PyTorch
# Let pip resolve dependencies dynamically with increased timeout
RUN pip install --default-timeout=1000 --no-cache-dir concrete-ml torchvision pytorch-lightning pydicom numpy --extra-index-url https://download.pytorch.org/whl/cpu

# Copy Source Code ONLY (Data is excluded via .dockerignore)
COPY . .

# Set Python Path
ENV PYTHONPATH=/app

# Default Command: Help
CMD ["python", "--version"]

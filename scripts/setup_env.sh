#!/bin/bash
# FPGA Knowledge Agent — Environment Setup Script
# Run on the remote AUP Learning Cloud environment

set -e

echo "=== Step 1: Check hardware ==="
lscpu | grep "Model name" || true
free -h
rocminfo 2>/dev/null | grep "Name" || echo "[WARN] rocminfo not found — GPU may not be available"
vulkaninfo 2>/dev/null | grep "deviceName" || echo "[WARN] vulkaninfo not found — Vulkan may not be available"

echo ""
echo "=== Step 2: Install system dependencies ==="
sudo apt-get update -qq
sudo apt-get install -y -qq build-essential cmake git wget curl python3 python3-pip python3-venv

echo ""
echo "=== Step 3: Setup Python virtual environment ==="
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip setuptools wheel

echo ""
echo "=== Step 4: Install Python dependencies ==="
pip install -r requirements.txt

echo ""
echo "=== Step 5: Build llama.cpp ==="
if [ ! -d "llama.cpp" ]; then
    git clone --depth 1 https://github.com/ggerganov/llama.cpp
fi
cd llama.cpp
mkdir -p build && cd build

# Try Vulkan first, fall back to CPU-only
if cmake .. -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release 2>/dev/null; then
    echo "[INFO] Building with Vulkan backend"
else
    echo "[WARN] Vulkan not available, building CPU-only (OpenBLAS)"
    cmake .. -DGGML_OPENBLAS=ON -DCMAKE_BUILD_TYPE=Release
fi
cmake --build . --config Release -j 4

echo ""
echo "=== Setup complete ==="
echo "Run 'source venv/bin/activate' to activate the Python environment"

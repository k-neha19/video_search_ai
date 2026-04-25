#!/bin/bash
# ============================================================
# VideoSearch AI — One-shot setup & run script
# Usage:  bash run.sh
# ============================================================

echo ""
echo "======================================================"
echo "  VideoSearch AI — Setup & Launch"
echo "======================================================"
echo ""

# Step 1: Create virtual environment
echo "[1/4] Creating virtual environment..."
python3 -m venv .venv
source .venv/bin/activate

# Step 2: Install dependencies
echo "[2/4] Installing dependencies..."
pip install -r requirements.txt --quiet

# Step 3: Create required directories
echo "[3/4] Creating project directories..."
mkdir -p frames index results logs eval thumbnails

# Step 4: Launch Streamlit
echo "[4/4] Launching Streamlit UI..."
echo ""
echo "  Open your browser at:  http://localhost:8501"
echo "  Press Ctrl+C to stop."
echo ""
streamlit run app.py

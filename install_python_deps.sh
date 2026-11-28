#!/bin/bash
set -e

# Find the workspace root.
# Run from the catkin workspace: bash src/TCC-IRoNL/install_python_deps.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$SCRIPT_DIR"
WORKSPACE_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
VENV_DIR="$WORKSPACE_DIR/TCC-IRoNLEnv"

echo "=========================================="
echo "TCC-IRoNL Dependency Installer"
echo "=========================================="
echo "Workspace: $WORKSPACE_DIR"
echo "Virtualenv: $VENV_DIR"
echo ""
if command -v python3.8 >/dev/null 2>&1; then
    PYTHON_BIN="python3.8"
else
    PYTHON_BIN="python3"
fi

PYTHON_VERSION="$($PYTHON_BIN --version 2>&1 | awk '{print $2}')"
REQUIRED_VERSION="3.8"

if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" != "$REQUIRED_VERSION" ]; then
    echo "ERROR: Python 3.8+ required. Found: $PYTHON_VERSION ($PYTHON_BIN)"
    exit 1
fi

echo "Python: $PYTHON_VERSION ($PYTHON_BIN)"

if [ -d "$VENV_DIR" ]; then
    echo "Virtual environment already exists at $VENV_DIR"
    if [ -t 0 ]; then
        read -p "Recreate? (y/N): " RECREATE
        if [[ $RECREATE =~ ^[Yy]$ ]]; then
            rm -rf "$VENV_DIR"
            "$PYTHON_BIN" -m venv "$VENV_DIR"
            echo "Virtual environment recreated"
        else
            echo "Using existing virtual environment"
        fi
    else
        echo "Non-interactive shell detected; keeping existing virtual environment"
    fi
else
    "$PYTHON_BIN" -m venv "$VENV_DIR"
    echo "Virtual environment created"
fi

source "$VENV_DIR/bin/activate"
pip install --upgrade pip setuptools wheel

echo ""
echo "Installing core dependencies..."
echo ""

# PyTorch with CUDA 11.8 support
pip install "torch==2.0.1+cu118" "torchvision==0.15.2+cu118" \
    --extra-index-url https://download.pytorch.org/whl/cu118

# Segment Anything Model
pip install "git+https://github.com/facebookresearch/segment-anything.git"

# LLM provider SDKs
pip install "openai>=1.40"
pip install "google-generativeai"   # Gemini
pip install "anthropic"             # Claude

# ROS Python bridge
pip install rospkg catkin_pkg

# Perception node (vlm_node_SAM.py): CLIP via transformers, Kalman tracking, geometry
pip install opencv-python Pillow numpy scipy filterpy transformers

# Destination matching (destination_resolver.py)
pip install rapidfuzz sentence-transformers

# Voice input and speech output for the Tk chat GUI (chatGUI_SR.py)
pip install SpeechRecognition PyAudio gTTS pyttsx3

# Misc utilities
pip install pyyaml python-dotenv requests tqdm

# The TCC-IRoNL toolkit itself (tcc_ironl/), which the tcc_ros nodes import.
# Installed in editable mode, so changes to tcc_ironl/ take effect without reinstalling.
pip install -e "$REPO_DIR[all]"

echo ""
echo "=========================================="
echo "Installation Complete!"
echo "=========================================="
echo ""
echo "To activate the environment:"
echo "  source $VENV_DIR/bin/activate"
echo ""
echo "To verify the install:"
echo "  python -c \"import torch; print('PyTorch:', torch.__version__)\""
echo "  python -c \"import openai; print('OpenAI:', openai.__version__)\""
echo "  tcc-ironl doctor"
echo ""

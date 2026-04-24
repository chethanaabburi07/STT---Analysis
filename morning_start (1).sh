set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
HF_TOKEN=""

MODEL_DIR_QWEN="/workspace/models/Qwen2.5-32B-Instruct-AWQ"
MODEL_DIR_GEMMA="/workspace/models/gemma-3-27b-it-w4a16"

echo "============================================================"
echo "  Holidays Pipeline — Morning Startup"
echo " $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo " GPU: 2x A40 = 96 GB VRAM"
echo "============================================================"


echo ""
echo "[1/4] Installing Python dependencies..."
pip install \
    vllm \
    huggingface-hub \
    google-cloud-storage \
    openpyxl \
    pandas \
    tzdata \
    autoawq \
    compressed-tensors
echo "  Done ✓"

echo ""
echo "[2/4] Downloading model weights..."


echo ""
echo "  [Pass 1] Checking Qwen-2.5-32B-Instruct-AWQ..."
if [ -f "$MODEL_DIR_QWEN/config.json" ]; then
    echo "  Qwen already downloaded ✓ — skipping"
else
    echo "  Downloading Qwen-2.5-32B-Instruct-AWQ (~20 GB)..."
    mkdir -p "$MODEL_DIR_QWEN"
    huggingface-cli download Qwen/Qwen2.5-32B-Instruct-AWQ \
        --local-dir "$MODEL_DIR_QWEN" \
        --token "$HF_TOKEN"
    echo "  Qwen downloaded ✓"
fi


echo ""
echo "  [Pass 2] Checking gemma-3-27b-it-quantized.w4a16..."
if [ -f "$MODEL_DIR_GEMMA/config.json" ]; then
    echo "  Gemma w4a16 already downloaded ✓ — skipping"
else
    echo "  Downloading RedHatAI/gemma-3-27b-it-quantized.w4a16 (~19 GB)..."
    mkdir -p "$MODEL_DIR_GEMMA"
    huggingface-cli download RedHatAI/gemma-3-27b-it-quantized.w4a16 \
        --local-dir "$MODEL_DIR_GEMMA" \
        --token "$HF_TOKEN"
    echo "  Gemma w4a16 downloaded ✓"
fi

echo ""
echo "  Model locations:"
echo "    Pass 1 (port 8000): $MODEL_DIR_QWEN     [AWQ]"
echo "    Pass 2 (port 8001): $MODEL_DIR_GEMMA    [compressed-tensors w4a16]"
echo "  Combined download: ~39 GB  |  Combined VRAM: ~38 GB / 96 GB"


echo ""
echo "[3/4] Clearing any stale vLLM processes..."
pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
sleep 10
echo "  Done ✓"

echo ""
echo "[4/4] Starting pipeline..."
echo "  Pass 1: Qwen-2.5-32B-Instruct-AWQ         port 8000  quant=awq"
echo "  Pass 2: gemma-3-27b-it-quantized.w4a16     port 8001  quant=compressed-tensors"
echo "  Both servers start simultaneously on 96 GB VRAM."
echo "  Hourly reports: 09:00 – 23:00 UK time"
echo "  Auto-stop: 60 min idle after 23:00 UK"
echo ""
cd "$SCRIPT_DIR"
python pipeline.py

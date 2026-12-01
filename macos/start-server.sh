#!/bin/bash
# macOS 启动脚本：启动 voice-asr (Qwen3-ASR-1.7B, Apple Silicon MPS)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export VOICE_ASR_HOST="${VOICE_ASR_HOST:-127.0.0.1}"
export VOICE_ASR_PORT="${VOICE_ASR_PORT:-8765}"
export VOICE_ASR_DEVICE="${VOICE_ASR_DEVICE:-auto}"
VOICE_ASR_LAUNCH_AGENT="${VOICE_ASR_LAUNCH_AGENT:-com.voice-asr.server}"

# 仅在未显式设置 HF_HUB_OFFLINE 且本地已有完整模型权重时启用离线模式
if [ -z "${HF_HUB_OFFLINE:-}" ]; then
  HF_CACHE_BASE="${HF_HOME:-$HOME/.cache/huggingface}"
  SNAP_DIR="$HF_CACHE_BASE/hub/models--Qwen--Qwen3-ASR-1.7B-hf/snapshots"
  if [ -d "$SNAP_DIR" ] && find "$SNAP_DIR" -maxdepth 2 \( -name 'model.safetensors' -o -name 'model.safetensors.index.json' -o -name 'pytorch_model.bin' \) 2>/dev/null | grep -q .; then
    export HF_HUB_OFFLINE=1
  fi
fi

if [ "${XPC_SERVICE_NAME:-}" != "$VOICE_ASR_LAUNCH_AGENT" ]; then
  if curl -s --max-time 2 "http://$VOICE_ASR_HOST:$VOICE_ASR_PORT/health" 2>/dev/null | grep -q '"model"'; then
    echo "voice-asr 服务已在运行: http://$VOICE_ASR_HOST:$VOICE_ASR_PORT"
    exit 0
  fi
fi

cd "$ROOT"
exec "$ROOT/.venv/bin/python" "$ROOT/app.py"

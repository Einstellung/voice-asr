#!/bin/bash
# 命令行转写工具：./macos/transcribe.sh <音频文件> [语言，如 zh / en / auto]
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "用法: $0 <音频文件> [语言代码，默认 zh]" >&2
  exit 1
fi

AUDIO_FILE="$1"
LANGUAGE="${2:-zh}"
HOST="${VOICE_ASR_HOST:-127.0.0.1}"
PORT="${VOICE_ASR_PORT:-8765}"

if [ ! -f "$AUDIO_FILE" ]; then
  echo "找不到文件: $AUDIO_FILE" >&2
  exit 1
fi

curl -sS -f \
  -F "file=@$AUDIO_FILE" \
  -F "response_format=text" \
  -F "language=$LANGUAGE" \
  "http://$HOST:$PORT/v1/audio/transcriptions"
echo

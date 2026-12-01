# voice-asr macOS 使用指南（Apple Silicon MPS + 原生语音胶囊）

本目录提供 [Einstellung/voice-asr](https://github.com/Einstellung/voice-asr) 的 macOS（Apple Silicon MPS）服务端启动脚本与原生菜单栏听写客户端 `Voice Dictate.app`。

## 整体链路

```text
全局快捷键录音（Voice Dictate.app：16kHz PCM WAV + 悬浮磨砂胶囊 HUD）
  ├─ 边说边预览：POST /v1/audio/transcriptions (interim=1) -> 光标附近实时纠偏字幕
  └─ 结束精解：POST http://127.0.0.1:8765/v1/audio/transcriptions
        └─> voice-asr (app.py + audio_utils.py, Apple Silicon MPS)
              ├─ 帧级静音过滤 + Prompt Echo 拦截（防止纯底噪幻觉）
              ├─ 低音量人声归一化到 -20 dBFS（避免小声说话漏字）
              └─ Qwen3-ASR-1.7B 推理 -> 返回文本并自动 Cmd+V 粘贴到当前光标
```

## 核心特性

- **悬浮语音胶囊 HUD**：黑曜石磨砂玻璃胶囊（录音波形 / 转写扫光 / 完成对勾 / 静音警告单胶囊提示）。
- **光标附近实时流式字幕**：基于 LocalAgreement-2 稳定策略，边说边出字幕并在停顿时原地收敛纠偏，`interim=1` 不污染本地 `corpus/`。
- **独立原生设置窗口（可选构建 `ui/`）**：基于 `WKWebView` 展示设置页，支持自定义全局快捷键（切换模式 / 按住说话模式）、热词表 `context.txt` 在线热编辑、系统权限一键直达与最近识别记录查看。
- **固定本地签名证书**：通过 `setup-codesign.sh` 创建本地开发签名证书，避免每次重编 `Voice Dictate.app` 后 macOS 重新索要麦克风 / 辅助功能 / 输入监控权限。

## 快速部署

### 1. 准备 Python 环境与本地后端

```bash
# 建议使用 Python 3.12+
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 启动推理服务（首次运行会下载 Qwen/Qwen3-ASR-1.7B-hf，约 4GB）
./macos/start-server.sh
```

验证服务是否就绪：

```bash
curl -s http://127.0.0.1:8765/health
```

### 2. 构建设置面板前端（可选）

如果希望在菜单栏点击「设置…」打开图形化设置窗口，需先打包 `ui/`（服务端会自动挂载 `ui/dist` 到 `/ui/`）：

```bash
cd ui
npm install
npm run build
cd ..
```

### 3. 配置固定本地代码签名证书（推荐）

macOS 会在应用二进制签名变化后失效 TCC 权限记录。先执行一次证书配置脚本，再编译应用：

```bash
./macos/setup-codesign.sh
```

### 4. 编译并打包 `Voice Dictate.app`

```bash
./macos/build-app.sh
open "$HOME/Applications/Voice Dictate.app"
```

可通过环境变量自定义端口或 Bundle ID（如同时运行多个本地服务时）：

```bash
VOICE_ASR_PORT=8765 VOICE_ASR_BUNDLE_ID=com.voice-asr.dictate ./macos/build-app.sh
```

## 首次权限授权（必须）

请在「系统设置 → 隐私与安全性」中为 **`Voice Dictate`** 开启以下三项权限（也可在设置页或菜单栏菜单一键跳转）：

1. **麦克风**：允许录制语音
2. **输入监控**：允许全局监听听写快捷键（如 `Fn` 或自定义组合键）
3. **辅助功能**：允许识别完成后自动模拟 `Cmd+V` 粘贴到当前输入框

## 命令行转写工具

```bash
./macos/transcribe.sh 音频文件.wav zh
```

## LaunchAgents 常驻管理（可选）

若使用 `launchctl` 托管服务（默认标签 `com.voice-asr.server` / `com.voice-asr.dictate`）：

```bash
# 查看状态
launchctl print gui/$(id -u)/com.voice-asr.server
launchctl print gui/$(id -u)/com.voice-asr.dictate

# 重启服务
launchctl kickstart -k gui/$(id -u)/com.voice-asr.server
launchctl kickstart -k gui/$(id -u)/com.voice-asr.dictate
```

日志默认位置（如在 plist 中配置重定向）：

- 服务端：`/tmp/voice-asr.out.log`、`/tmp/voice-asr.err.log`
- 客户端：`/tmp/voice-asr-dictate.out.log`、`/tmp/voice-asr-dictate.err.log`

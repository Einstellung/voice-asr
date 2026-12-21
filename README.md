# voice-asr：本地多模态大模型语音输入后端（Qwen3-ASR + fcitx5-vinput）

面向 Linux 桌面端（`fcitx5` + [fcitx5-vinput](https://github.com/xifan2333/fcitx5-vinput)）的轻量级语音识别服务：本地部署 [`Qwen/Qwen3-ASR-1.7B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) 或专为**办公室超小声 / 耳语 + 中英混说**微调发布的 [`xinyuan-h/Qwen3-ASR-1.7B-Whisper`](https://huggingface.co/xinyuan-h/Qwen3-ASR-1.7B-Whisper)（`transformers` 原生 `AutoModelForMultimodalLM`），提供 OpenAI 兼容的 `/v1/audio/transcriptions` 接口，并支持**响度归一化、静态/实时动态热词、以及可选的零显存云端门控错词纠错（`DeepSeek-V4.1-Flash` + 拼音词表护栏）**。完整实验数据见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

## 整体链路

```text
长按右 Alt 录音 (fcitx5-vinput)
  └─> vinput VAD + 音频归一化
        └─> provider.openai-compatible.batch (stdin PCM -> WAV POST)
              └─> voice-asr (127.0.0.1:8765)
                    ├─ 响度归一化 (-20 dBFS) + 静音过滤
                    ├─ 静态热词 (context.txt) + 当前焦点会话实时动态热词
                    ├─ 本地 Qwen3-ASR (bf16) 识别 + token 置信度提取
                    └─ [可选] min_p < 0.75 门控 (~72% 高置信句直接跳过，0 额外延迟)
                          └─> 低置信句直连 DeepSeek-V4.1-Flash (关思考) + 拼音词表护栏
                                └─> 文本上屏（异常/超时自动回退 Qwen3-ASR 原文）
```

## Hugging Face 模型说明

本项目支持直接切换不同尺寸与微调版本的 Hugging Face 模型（通过 `VOICE_ASR_MODEL` 与 `VOICE_ASR_LORA_DIR` 控制）：

| Hugging Face 仓库 | 定位与实测核心指标 | 协议 | 配置方式 |
|---|---|---|---|
| **[`xinyuan-h/Qwen3-ASR-1.7B-Whisper`](https://huggingface.co/xinyuan-h/Qwen3-ASR-1.7B-Whisper)** | **推荐（小声 / 耳语 + 中英混说专项微调版）**：`AISHELL6-Whisper` 耳语 CER 从 `3.35%` 降至 **`2.09%`**（**-37.6%**）；20 句超小声中英评测从 `11.61%` 降至 **`7.11%`**（`Raw` **`6.64%`**），纯本地追平云端闭源 `qwen3-asr-flash` | `CC BY-NC-SA 4.0`（仅非商用 / 科研） | **方式 1（直接加载合并权重）**：设 `VOICE_ASR_MODEL=xinyuan-h/Qwen3-ASR-1.7B-Whisper`<br>**方式 2（在原版上挂 `lora/`，仅 ~94 MB）**：保持默认 `VOICE_ASR_MODEL`，设 `VOICE_ASR_LORA_DIR=/path/to/lora` |
| **[`Qwen/Qwen3-ASR-1.7B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf)** | **默认官方 1.7B 底座**：通用中英识别稳健，显存约 `4.1–4.8 GB` | `Apache-2.0`（可商用） | 默认即用（自动锁定 revision `bcd2b5b7f32b480ab5790554cfa8347f246a14f3`） |
| **[`Qwen/Qwen3-ASR-0.6B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf)** | **轻量省显存版**：约占一半显存，适合 4–6 GB 显存设备 | `Apache-2.0`（可商用） | 设 `VOICE_ASR_MODEL=Qwen/Qwen3-ASR-0.6B-hf` |

### 关于 [`xinyuan-h/Qwen3-ASR-1.7B-Whisper`](https://huggingface.co/xinyuan-h/Qwen3-ASR-1.7B-Whisper)

该模型是我们面向**开放办公场景超小声说话**专门微调并公开发布的仓库，内含两套权重格式：

- **根目录完整 BF16 权重（约 `3.8 GB`）**：可直接设置 `VOICE_ASR_MODEL=xinyuan-h/Qwen3-ASR-1.7B-Whisper` 加载（[app.py](app.py) 会自动识别非默认底座、不套用原版 revision）。
- **`lora/` 轻量 PEFT 适配器（`audio_lora` + `llm_lora`，共约 `94 MB`）**：保留 `Qwen/Qwen3-ASR-1.7B-hf` 为底座并设置 `VOICE_ASR_LORA_DIR` 指向本地 `lora/` 目录，启动时由 [lora_utils.py](lora_utils.py) 零 `peft` 依赖原位合并。
- **核心微调方法**：
  1. **标点对齐（`AISHELL6-Whisper`）**：在不改动任何原始字符的前提下恢复原生标点，消除原始无标点语料与 `Qwen3-ASR` 分布冲突，使初始训练损失下降 17 倍（`2.18 -> 0.128`）。
  2. **防遗忘联合 LoRA**：冻结 `multi_modal_projector`，仅对 `audio_tower` 与 `language_model` 施加 FP32 LoRA（`r=16, alpha=32`，2,451 万可训练参数，占总参数 `1.19%`），避免只微调编码器带来的中英混说对齐漂移（只训 `audio_tower` 时 `Raw CER` 会恶化到 `17.30%`）。
  3. **双态增强 + 英文回放 + Prompt 联合训练**：混合 `AISHELL6-Whisper` 与 `openslr/librispeech_asr` 英文回放，施加 `-48` 至 `-18 dBFS` 响度缩放与办公噪声，并在 `40%` 批次随机注入双语热词 Prompt，确保微调收益与 `context.txt` / 动态热词可正交叠加。
- **隐私与协议提示**：发布权重未使用任何个人或私有录音；因微调使用了 [`SMIIP-lab/AISHELL6-Whisper`](https://huggingface.co/datasets/SMIIP-lab/AISHELL6-Whisper)，该微调仓库遵循 **`CC BY-NC-SA 4.0`**（仅限非商用及学术研究）。若需商业部署，请使用 `Apache-2.0` 的 [`Qwen/Qwen3-ASR-1.7B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) 或 [`Qwen/Qwen3-ASR-0.6B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf)。

## 算法对比与实测效果

### 一、语音识别模型对比（超小声 / 耳语 + 中英混说）

测试基准：① [`AISHELL6-Whisper`](https://huggingface.co/datasets/SMIIP-lab/AISHELL6-Whisper) 公开测试子集（`1,000` 句未见说话人：`500` 耳语 + `500` 正常，无 Prompt）；② 20 句超小声中英混合开发口述集（`-44` 至 `-48 dBFS` 近场轻声，422 字，含 `21` 个英文技术术语）。

| 模型 / 方案 | `AISHELL6` 耳语 (n=500) | `AISHELL6` 正常 (n=500) | 20 句小声中英 CER（预处理 / 热词） | 英文术语命中 | 备注 |
|---|---:|---:|---|---:|---|
| `Whisper large-v3` | — | — | `27.25%` (Raw) / `18.72%` (Norm) | — | 对低音量极敏感 |
| `FunAudioLLM/SenseVoiceSmall` | — | — | `25.59%` (Norm, 无词表) | `5/21` | 小声与英文术语漏识严重 |
| `Gemma 4 E4B`（BF16 原生直听） | `64.36%` | `11.10%` | `53.79%` (Norm + 词表) | `9/21` | 约 `15.1 GB` 显存，未微调抗耳语弱 |
| `Qwen/Qwen3-ASR-0.6B-hf`（Base） | `5.57%` | `0.72%` | `14.22%` (Raw) / `11.85%` (Norm+词表) | `14/21` | 气声耳语偏弱 |
| `Qwen/Qwen3-ASR-1.7B-hf`（Base） | `3.35%` | `0.58%` | `10.43%` (Raw) / `11.61%` (Norm) / `8.77%` (Norm+词表) | `17/21` | 默认开源底座 |
| 云端 `qwen3-asr-flash`（闭源 API） | — | — | `7.82%` (Raw) / `6.64%` (Norm+领域词表) | `18/21` | 需音频上传云端 |
| **`xinyuan-h/Qwen3-ASR-1.7B-Whisper`** | **`2.09%`** | **`0.48%`** | **`6.64%` (Raw) / `7.11%` (Norm+词表)** | **`17/21`** | **耳语 CER 降 37.6%，纯本地追平云端** |

### 二、错词纠错模型对比（本地小模型 vs 多模态 vs 云端 API）

为公平对比纠错模型本身的效果，以下各方案均基于同一份**微调版 `Qwen3-ASR-1.7B` 识别草稿与低置信 token 候选**进行同口径评测（`20 句中英 norm+ctx` 考察**专业术语与中英混说纠错收益**；`AISHELL6 1,000 句` 无任何专有词表，考察**纯普通话日常短句是否会被误改破坏**）：

| 纠错方案（接在微调版 `Qwen3-ASR-1.7B` 之后） | 额外显存 | 单句延迟（中位 / 均值 / 最坏） | `min_p<0.75` 门控均摊 | 20 句中英 `norm+ctx`（纠错收益） | 纯普通话防误改测试：`AISHELL6` 1,000 句（耳语 / 正常字错率） | 千句成本与部署评价 |
|---|---:|---|---|---|---|---|
| **仅微调版 `Qwen3-ASR-1.7B`（无纠错基线）** | `0 MB` | `0 ms` | `0 ms` | `7.35% (19/21)` | `2.39% / 0.47%` | `¥0`，纯本地基线 |
| `+ Qwen3-4B-Instruct-2507 (BF16)` | `+7,672 MB` | `391 / 423 ms` | `117 ms` | `6.40% (20/21)` | `2.43% / 0.47%` *(无护栏 `2.65% / 0.65%`)* | 12GB 显卡无法与 `1.7B` 共存 |
| `+ Qwen3-4B-Instruct-2507 (4-bit NF4)` | `+2,530 MB` *(峰 5.86G)* | `852 / 1,078 ms` | `298 ms` | `7.82% (19/21)` | `2.37% / 0.44%` *(无护栏 `2.57% / 1.20%`)* | 占 2.5G 显存且中英混合量化退化 |
| `+ Qwen2.5-7B-Instruct (BF16 / NF4)` | `+5,290 MB+` | — | — | `7.58% (19/21)` | `2.58% / 0.52%` | 显存超限且效果弱于 `Qwen3-4B` |
| `+ Gemma 4 E4B (BF16 带音频重听)` | `+15,147 MB` | `2,993 ms` | — | `6.64% (19/21)` | — | 显存与延迟双高，性价比低 |
| `+ Meta Muse Ember 1.1` *(OpenRouter `minimal`)* | `0 MB` | `2,292 / 2,475 ms` *(长尾 `10.1s`)* | `683 ms` | **`5.69%`** RAW / `5.92%` GUARD (`20/21`) | *(75 句抽样 `2.92% / 1.02%`)* | 限免后门控 `$0.048`；强制思考无法关闭，实时偏慢 |
| **`+ DeepSeek-V4.1-Flash`** *(直连关思考 + 护栏)* | **`0 MB`** | **`832 / 823 ms`** *(P95 `1.13s`)* | **`241 ms`** | **`5.92% (20/21)`** *(RAW/GUARD 同)* | **`2.37% / 0.49%`** *(无护栏 `2.47% / 0.64%`)* | **实测 `¥0.04 / 1,042 句`**，零显存最均衡 |

### 三、端到端典型修复示例（20 句小声中英公开测试集）

| `Qwen3-ASR-1.7B` 原版 | `xinyuan-h/Qwen3-ASR-1.7B-Whisper` | `+ DeepSeek-V4.1-Flash` 纠错 | 修复效果 |
|---|---|---|---|
| `书法用的是 F C I T X ...` | **`输入法用的是 fcitx5 ...`** | `输入法用的是 fcitx5 ...` | `Qwen3-ASR-1.7B-Whisper` 修复中文耳语同音字与术语 |
| `请把 Redmine / Redmi 里的安装步骤更新一下` | **`请把 README 里的安装步骤更新一下`** | `请把 README 里的安装步骤更新一下` | `Qwen3-ASR-1.7B-Whisper` 修复英文代码库词 |
| `把日志线级别调成第八` | **`把日志线级别调成 debug`** | **`把日志级别调成 debug`** | `Qwen3-ASR-1.7B-Whisper` 修 `debug`，`DeepSeek-V4.1-Flash` 修 `日志线级别` |
| `这个演员在手机上显示不全` | **`这个页面在手机上显示不全`** | `这个页面在手机上显示不全` | `Qwen3-ASR-1.7B-Whisper` 消除无声调中文同音歧义 |
| `这个导刊儿太大了` | `这个导刊儿太大了` | **`这个Docker太大了`** | 声学备选 + 词表护栏辅助 `DeepSeek-V4.1-Flash` 救回 `Docker` |

### 四、关键工程结论

1. **专精耳语微调远胜通用多模态裸听**：`AISHELL6` 耳语集上微调后 `1.7B` 为 **`2.09%`**，而未微调的原生多模态 `Gemma 4 E4B` 达 `64.36%`。
2. **云端非思考模型补齐最后一块短板**：关闭思考链直连 `DeepSeek-V4.1-Flash` 后，以 **`0` 额外显存**把 20 句中英 CER 从 `7.35%` 进一步压到 **`5.92% (20/21)`**，且没有 `Muse Ember 1.1` 的隐藏思考长尾（`2.5–10.1s`）。
3. **拼音词表护栏不可或缺**：没有护栏时，`Qwen3-4B NF4` 会把正常普通话误改率从 `0.47%` 推高到 `1.20%`、`DeepSeek` 也会从 `0.47%` 升至 `0.64%`；叠加确定性护栏后全部压回 **`0.44%–0.50%`**。
4. **置信度门控实现“绝大多数句零上传、零等待”**：`min_p < 0.75` 直接跳过 **`72.4%`** 的高置信句子，均摊纠错延迟仅 **`+241 ms`**。更多消融与门控阈值扫频详见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

## 特性

- **纯本地离线推理**：模型加载后常驻 GPU（bf16 约占 `4.1–4.8 GB` 显存），配合 `HF_HUB_OFFLINE=1` 不联网即可工作。
- **低音量友好**：参考 [audio_utils.py](audio_utils.py)，仅对高于 `-50 dBFS` 的有声片段计算 RMS 并归一化到 `-20 dBFS`（最大增益 `+40 dB`，峰值限幅 `±0.99`），避免小声说话漏字。
- **空输入 / 静音拦截**：短于 `0.3s` 或有声片段不足 `0.1s` 的录音直接返回空字符串，防止大模型产生幻觉。
- **热词表热重载**：修改 [context.txt](context.txt) 后无需重启服务，下一次请求自动按文件 mtime 重新加载。
- **实时动态热词**：每次请求即时反向读取当前焦点终端/编辑器所在会话（支持 Antigravity / Claude Code / Codex）的上一条助手回复，结合 X11 活动窗口标题、工作区归属与 15 分钟有效期防串台后，纯本地提取精简热词拼入 `context.txt`（零额外依赖，耗时通常 `< 15 ms`；可通过 `GET /hotwords` 实时预览）。
- **可选零显存云端纠错**：默认关闭（保持纯本地离线与零上传）；开启后利用 `Qwen3-ASR` token 置信度门控（`min_p < 0.75`）跳过约 `72%` 高置信正常句，仅将低置信句结合声学备选、词表与近 3 句历史直连 `DeepSeek-V4.1-Flash`（关思考模式 + 拼音/词表护栏），零额外显存、均摊延迟 ~`241 ms`、断网超时自动回退原文。
- **可选语料留存**：保存 16kHz 单声道原始音频与识别元数据（`records.jsonl` 含 `corrected_text` 字段），便于后续微调或评测（默认不入 Git）。

## 目录结构

```text
voice-asr/
├── app.py                        # FastAPI + Qwen3-ASR 推理与服务入口
├── audio_utils.py                # 16kHz 解码、静音检测与响度归一化
├── corrector.py                  # Qwen3-ASR 低置信提取 + 可选云端纠错与拼音护栏
├── hotwords.py                   # 上一轮会话动态热词提取与防串台选择
├── lora_utils.py                 # PEFT LoRA 权重启动期原位合并（免 peft 依赖）
├── context.txt                   # 术语表 / 上下文 prompt（支持热重载）
├── pyproject.toml / uv.lock      # Python 3.12 锁定依赖
├── requirements.txt              # pip 等价依赖列表
├── systemd/voice-asr.service     # systemd --user 服务模板
├── examples/
│   ├── vinput-config.json        # fcitx5-vinput 脱敏配置模板
│   └── fcitx5-vinput.conf        # fcitx5 按键配置示例（Alt_R / Control_R / Shift_R）
├── tests/
│   ├── test_audio_utils.py       # 音频处理离线单元测试
│   ├── test_corrector.py         # 云端纠错、护栏与低置信提取单元测试
│   ├── test_hotwords.py          # 动态热词提取与窗口隔离单元测试
│   ├── test_lora_utils.py        # LoRA 合并离线单元测试
│   └── smoke_test.py             # HTTP 接口冒烟测试
└── docs/BENCHMARKS.md            # 完整模型对比与消融评测记录
```

## 快速开始

### 1. 安装依赖并准备模型

需要 Python 3.12–3.13 与 NVIDIA GPU（1.7B 约 5 GB 可用显存）：

```bash
uv sync
# 首次运行需从 Hugging Face 缓存或下载模型（默认 Qwen/Qwen3-ASR-1.7B-hf；小声耳语可设 VOICE_ASR_MODEL=xinyuan-h/Qwen3-ASR-1.7B-Whisper）
.venv/bin/python app.py
```

若下载模型时遇到传输卡死，可尝试 `HF_HUB_DISABLE_XET=1`。确认服务就绪：

```bash
curl -s http://127.0.0.1:8765/health
curl -s http://127.0.0.1:8765/hotwords
```

### 2. 安装并配置 fcitx5-vinput（Ubuntu 24.04 示例）

```bash
sudo add-apt-repository ppa:xifan2333/ppa
sudo apt update
sudo apt install fcitx5-vinput-lite

systemctl --user enable --now vinput-daemon.service
fcitx5 -r
```

添加 OpenAI 兼容 provider 并参考 [examples/vinput-config.json](examples/vinput-config.json) 修改 `~/.config/vinput/config.json`：

```bash
vinput provider add provider.openai-compatible.batch
vinput provider use provider.openai-compatible.batch
```

关键注意事项：
- **`no_proxy` / `NO_PROXY`**：`vinput` 的批处理脚本基于 Python `urllib`，若系统设置了 HTTP 代理，必须在 provider `env` 中加 `"no_proxy": "127.0.0.1,localhost"`。
- **`VINPUT_ASR_API_KEY`**：`openai-compatible/batch` 脚本会校验该字段非空，填 `"local"` 即可，本服务不校验具体值。
- **按键参考**：见 [examples/fcitx5-vinput.conf](examples/fcitx5-vinput.conf)（长按 `Alt_R` 说话、短按切换；`Control_R` 命令模式；`Shift_R` 打开命令面板）。
- **可选 LLM 二次处理**：当前示例 `llm.providers` 为空、默认走 `__raw__` 原文上屏；如需接文本大模型做标点润色或语音改写，可在 `vinput` 的 `llm` 与 `scenes` 字段中配置兼容 OpenAI 的文本模型。

改完后重启 daemon：

```bash
systemctl --user restart vinput-daemon.service
```

### 3. 配置 systemd 用户常驻服务

```bash
mkdir -p ~/.config/systemd/user
cp systemd/voice-asr.service ~/.config/systemd/user/
# 编辑 ~/.config/systemd/user/voice-asr.service，将 WorkingDirectory 和 ExecStart 指向你的仓库路径
systemctl --user daemon-reload
systemctl --user enable --now voice-asr.service
journalctl --user -u voice-asr -f
```

需要释放显存跑其他训练/推理任务时：

```bash
systemctl --user stop voice-asr.service
```

### 4. 可选：启用零显存云端纠错（`DeepSeek-V4.1-Flash`）

默认完全关闭，保持纯本地离线与零文本上传；开启后**不增加任何本地显存占用**：

1. 将密钥写入独立权限文件（切勿写入仓库）：
   ```bash
   mkdir -p ~/.config/voice-asr
   cat > ~/.config/voice-asr/cloud.env <<'EOF'
   VOICE_ASR_CORRECTOR_API_KEY=你的_DeepSeek_API_Key
   EOF
   chmod 600 ~/.config/voice-asr/cloud.env
   ```
2. 在 `~/.config/systemd/user/voice-asr.service` 中加入：
   ```ini
   EnvironmentFile=-%h/.config/voice-asr/cloud.env
   Environment=VOICE_ASR_CORRECTOR=1
   Environment=VOICE_ASR_CORRECTOR_MODEL=deepseek-flash
   Environment=VOICE_ASR_CORRECTOR_MIN_PROB_GATE=0.75
   Environment=VOICE_ASR_CORRECTOR_DIRECT=1
   Environment=VOICE_ASR_CORRECTOR_TIMEOUT_S=3.0
   ```
3. 执行 `systemctl --user daemon-reload && systemctl --user restart voice-asr.service`，通过 `GET /health` 的 `corrector.active` 确认已启用。

## 环境变量说明

| 变量 | 默认值 | 说明 |
|---|---|---|
| `VOICE_ASR_HOST` / `VOICE_ASR_PORT` | `127.0.0.1` / `8765` | 监听地址与端口 |
| `VOICE_ASR_MODEL` / `VOICE_ASR_MODEL_REVISION` | `Qwen/Qwen3-ASR-1.7B-hf` / 自动 | Hugging Face 模型；仅默认底座自动锁定 `bcd2b5b7...`，切换其他 HF 仓库时留空即自动使用仓库默认分支 |
| `VOICE_ASR_LORA_DIR` | 空 | 可选 PEFT LoRA 适配器目录（含 `audio_lora/` 与/或 `llm_lora/`，启动时免 `peft` 原位合并） |
| `VOICE_ASR_DEVICE` | `cuda:0` | 推理设备 |
| `VOICE_ASR_LANGUAGE` | `Chinese` | 默认语言 |
| `VOICE_ASR_CONTEXT_FILE` | `./context.txt` | 热词/上下文文件 |
| `VOICE_ASR_SAVE_CORPUS` | `1` | 语料留存开关（`0` 关闭） |
| `VOICE_ASR_CORPUS_DIR` | `./corpus` | 语料保存根目录 |
| `VOICE_ASR_CORPUS_FORMAT` | `flac` | `flac` 或 `wav` |
| `VOICE_ASR_TARGET_DBFS` / `VOICE_ASR_FLOOR_DBFS` | `-20` / `-50` | 归一化目标电平与有效语音门限 |
| `VOICE_ASR_MIN_DURATION` / `VOICE_ASR_MIN_VOICED` | `0.3` / `0.1` | 过短/静音拦截阈值（秒） |
| `VOICE_ASR_MAX_NEW_TOKENS` | `1024` | 最大生成 token 数 |
| `VOICE_ASR_WARMUP` | `1` | 启动时是否空跑一次推理预热 |
| `VOICE_ASR_CACHE_SLACK_MB` | `512` | 显存缓存比预热后多出这么多 MB 时，请求结束后归还给驱动 |
| `VOICE_ASR_DYNAMIC_HOTWORDS` | `1` | 是否按请求实时抽取上一轮助手回复动态热词（`0` 关闭） |
| `VOICE_ASR_DYNAMIC_TTL_S` | `900` | 上一轮回复有效期（秒，默认 15 分钟；`<= 0` 不限） |
| `VOICE_ASR_DYNAMIC_MAX_TERMS` / `VOICE_ASR_DYNAMIC_MAX_CHARS` | `20` / `140` | 动态热词最大词数与最大字符数上限 |
| `VOICE_ASR_DYNAMIC_SOURCES` | `antigravity,claude,codex` | 启用的会话历史来源（逗号分隔） |
| `VOICE_ASR_DYNAMIC_WINDOW_CLASSES` | 常见终端与编辑器 | 允许注入动态热词的 X11 `WM_CLASS` 列表（设 `*` 放行全部窗口） |
| `VOICE_ASR_CORRECTOR` | `0` | 是否启用云端错词纠错（`1` 开启，`0` 关闭） |
| `VOICE_ASR_CORRECTOR_API_KEY` | 空（回退 `DEEPSEEK_API_KEY`） | 云端纠错 API Key（建议放 `cloud.env`，勿入 Git） |
| `VOICE_ASR_CORRECTOR_BASE_URL` / `VOICE_ASR_CORRECTOR_MODEL` | `https://api.deepseek.com/v1` / `deepseek-flash` | OpenAI 兼容接口地址与模型 ID |
| `VOICE_ASR_CORRECTOR_THINKING_DISABLED` | `1` | 对 DeepSeek 等支持模型关闭思考链以压低延迟（`0` 不传该字段） |
| `VOICE_ASR_CORRECTOR_EXTRA_BODY` | 空 | 可选 JSON 对象字符串，附加合并到云端请求体中 |
| `VOICE_ASR_CORRECTOR_MIN_PROB_GATE` | `0.75` | 低于该最低 token 概率时才触发云端纠错（`1.01` 表示全量触发） |
| `VOICE_ASR_CORRECTOR_CONF_THRESH` | `0.85` | 从 `Qwen3-ASR` 收集低置信候选词的概率阈值 |
| `VOICE_ASR_CORRECTOR_DIRECT` | `1` | 直连云端接口并忽略系统代理（国内接口推荐 `1`） |
| `VOICE_ASR_CORRECTOR_TIMEOUT_S` / `VOICE_ASR_CORRECTOR_MAX_TOKENS` | `3.0` / `128` | 请求超时（秒）与最大生成 token 数（超时自动回退原文） |
| `VOICE_ASR_CORRECTOR_HISTORY_TURNS` / `VOICE_ASR_CORRECTOR_HISTORY_TTL_S` | `3` / `300` | 传给纠错器的近期历史句数与有效期（秒） |

### 显存

PyTorch 的缓存分配器会留着处理过的最长那句话占的显存，长时间运行后进程显存只涨不降（实际在用的 allocated 不变）。每次请求结束时，若 `torch.cuda.memory_reserved()` 比预热后的基线多出 `VOICE_ASR_CACHE_SLACK_MB`（默认 512），就调用 `torch.cuda.empty_cache()` 归还，RTX 3060 上耗时 2–15 ms，下一次请求没有可测的变慢。推理固定在一个线程上跑，避免每个工作线程各占一份 cuBLAS 工作区。`GET /health` 返回 `allocated_mb` 和 `reserved_mb`；发生归还时请求日志会记下前后的 reserved。

## 测试

```bash
# 全量离线单元测试（音频处理 / 动态热词 / LoRA 合并 / 云端纠错护栏）
.venv/bin/python -m unittest discover -s tests -v

# HTTP 服务冒烟测试（需先启动服务）
.venv/bin/python tests/smoke_test.py http://127.0.0.1:8765
```

## 隐私与开源提示

- `corpus/` 目录包含本人语音录音与转写记录，已加入 `.gitignore`，切勿提交到公开仓库。
- `examples/` 中已移除本地用户名路径及密钥信息，提交前仍建议用 `git diff` 复核。

## License

[MIT + NO CLAUDE License (`MITNC-1.0` / `LicenseRef-MITNC-1.0`)](LICENSE)

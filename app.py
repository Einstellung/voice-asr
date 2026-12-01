"""Local OpenAI-compatible ASR service backed by Qwen3-ASR-1.7B (transformers native).

Endpoint used by fcitx5-vinput's `provider.openai-compatible.batch` script:
    POST /v1/audio/transcriptions   multipart: file, model, response_format, [language], [prompt], [temperature]

Run:  .venv/bin/python app.py      (all settings via VOICE_ASR_* env vars, see README.md)
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import threading
import time
import unicodedata
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import soundfile as sf
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from audio_utils import TARGET_SR, decode_to_16k_mono, normalize_level, speech_activity, voiced_stats

HERE = Path(__file__).resolve().parent
START_TIME = time.time()


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    return default if v is None else v.strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    host = _env("VOICE_ASR_HOST", "127.0.0.1")
    port = int(_env("VOICE_ASR_PORT", "8765"))
    model_id = _env("VOICE_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B-hf")
    model_revision = _env("VOICE_ASR_MODEL_REVISION", "bcd2b5b7f32b480ab5790554cfa8347f246a14f3")
    device = _env("VOICE_ASR_DEVICE", "auto")
    dtype = _env("VOICE_ASR_DTYPE", "auto")
    language = _env("VOICE_ASR_LANGUAGE", "Chinese")
    context_file = Path(_env("VOICE_ASR_CONTEXT_FILE", str(HERE / "context.txt")))
    save_corpus = _env_bool("VOICE_ASR_SAVE_CORPUS", True)
    corpus_dir = Path(_env("VOICE_ASR_CORPUS_DIR", str(HERE / "corpus")))
    corpus_format = _env("VOICE_ASR_CORPUS_FORMAT", "flac")  # flac | wav
    target_dbfs = float(_env("VOICE_ASR_TARGET_DBFS", "-20"))
    floor_dbfs = float(_env("VOICE_ASR_FLOOR_DBFS", "-50"))
    min_duration_s = float(_env("VOICE_ASR_MIN_DURATION", "0.3"))
    min_voiced_s = float(_env("VOICE_ASR_MIN_VOICED", "0.1"))
    max_new_tokens = int(_env("VOICE_ASR_MAX_NEW_TOKENS", "1024"))
    warmup = _env_bool("VOICE_ASR_WARMUP", True)
    config_file = Path(_env("VOICE_ASR_CONFIG_FILE", str(Path.home() / ".config" / "voice-asr" / "config.json")))


S = Settings()
log = logging.getLogger("voice-asr")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# OpenAI-style ISO codes -> Qwen3-ASR language names
LANG_MAP = {"zh": "Chinese", "zh-cn": "Chinese", "cmn": "Chinese", "en": "English", "yue": "Cantonese",
            "ja": "Japanese", "ko": "Korean", "auto": ""}
VALID_LANGUAGES = {"Chinese", "English", "Cantonese", "Japanese", "Korean", ""}


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


class ConfigStore:
    """Persistent user configuration stored in JSON with atomic writes."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self._data = self._defaults()
        self._load()

    @staticmethod
    def _defaults() -> dict:
        return {
            "trigger_mode": "toggle",
            "hotkey": "fn",
            "toggle_hotkey": "fn",
            "hold_hotkey": "",
            "streaming_preview": True,
            "hud_position": "bottom",
            "language": S.language if S.language in VALID_LANGUAGES else "Chinese",
            "save_corpus": bool(S.save_corpus),
            "target_dbfs": _clamp(S.target_dbfs, -35.0, -6.0),
            "floor_dbfs": _clamp(S.floor_dbfs, -70.0, -25.0),
        }

    def _sanitize(self, raw: dict, base: dict) -> dict:
        out = dict(base)
        if "trigger_mode" in raw and raw["trigger_mode"] in {"toggle", "hold"}:
            out["trigger_mode"] = raw["trigger_mode"]
        for key in ("toggle_hotkey", "hold_hotkey"):
            if key in raw and isinstance(raw[key], str):
                out[key] = raw[key].strip()[:32]
        if "hotkey" in raw and isinstance(raw["hotkey"], str) and raw["hotkey"].strip():
            out["hotkey"] = raw["hotkey"].strip()[:32]
            if out["trigger_mode"] == "toggle" and "toggle_hotkey" not in raw:
                out["toggle_hotkey"] = out["hotkey"]
            elif out["trigger_mode"] == "hold" and "hold_hotkey" not in raw:
                out["hold_hotkey"] = out["hotkey"]
        active_key = out["hold_hotkey"] if out["trigger_mode"] == "hold" else out["toggle_hotkey"]
        if active_key:
            out["hotkey"] = active_key
        if "streaming_preview" in raw:
            out["streaming_preview"] = bool(raw["streaming_preview"])
        if "hud_position" in raw and raw["hud_position"] in {"bottom", "top"}:
            out["hud_position"] = raw["hud_position"]
        if "language" in raw and isinstance(raw["language"], str):
            lang = raw["language"].strip()
            mapped = LANG_MAP.get(lang.lower(), lang)
            if mapped in VALID_LANGUAGES:
                out["language"] = mapped
        if "save_corpus" in raw:
            out["save_corpus"] = bool(raw["save_corpus"])
        if "target_dbfs" in raw:
            out["target_dbfs"] = round(_clamp(float(raw["target_dbfs"]), -35.0, -6.0), 1)
        if "floor_dbfs" in raw:
            out["floor_dbfs"] = round(_clamp(float(raw["floor_dbfs"]), -70.0, -25.0), 1)
        return out

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self._data = self._sanitize(loaded, self._data)
        except Exception:  # noqa: BLE001
            log.exception("failed to read config from %s, using defaults", self.path)

    def get(self) -> dict:
        with self.lock:
            return dict(self._data)

    def update(self, patch: dict) -> dict:
        with self.lock:
            updated = self._sanitize(patch, self._data)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(updated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.path)
            self._data = updated
            return dict(self._data)


config_store = ConfigStore(S.config_file)


class ContextFile:
    """Term/context prompt file, re-read whenever its mtime changes. Lines starting with '#' are ignored."""

    def __init__(self, path: Path):
        self.path, self._mtime, self._text = path, None, ""

    def get(self) -> str:
        try:
            m = self.path.stat().st_mtime_ns
        except FileNotFoundError:
            self._mtime, self._text = None, ""
            return ""
        if m != self._mtime:
            lines = [ln.strip() for ln in self.path.read_text(encoding="utf-8").splitlines()]
            self._text = " ".join(ln for ln in lines if ln and not ln.startswith("#"))
            self._mtime = m
            log.info("context reloaded from %s: %r", self.path, self._text)
        return self._text


    def parse_structured(self) -> dict:
        if not self.path.exists():
            return {"prefix": "", "words": [], "raw": ""}
        lines = [ln.strip() for ln in self.path.read_text(encoding="utf-8").splitlines()]
        active = [ln for ln in lines if ln and not ln.startswith("#")]
        raw = "\n".join(active)
        if not active:
            return {"prefix": "", "words": [], "raw": ""}
        first = active[0]
        prefix = ""
        rest_parts = []
        m = re.match(r"^(.*?)([：:])\s*(.*)$", first)
        if m:
            prefix = m.group(1).strip()
            if m.group(3).strip():
                rest_parts.append(m.group(3).strip())
            rest_parts.extend(active[1:])
        else:
            rest_parts = active
        words = []
        seen = set()
        for chunk in rest_parts:
            for item in re.split(r"[,，\n]+", chunk):
                w = item.strip()
                if w and w not in seen:
                    seen.add(w)
                    words.append(w)
        return {"prefix": prefix, "words": words, "raw": raw}

    def save_structured(self, prefix: str | None = None, words: list[str] | None = None,
                        raw: str | None = None) -> dict:
        comments = []
        if self.path.exists():
            for ln in self.path.read_text(encoding="utf-8").splitlines():
                if ln.lstrip().startswith("#"):
                    comments.append(ln)
                else:
                    break
        if not comments:
            comments = [
                "# 识别上下文提示（术语表）：非 # 开头的行会用空格拼起来，作为 Qwen3-ASR 的 prompt。",
                "# 改完保存即可，下一次请求自动生效，无需重启服务。",
            ]
        if raw is not None:
            body_lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        else:
            clean_words = []
            seen = set()
            for w in (words or []):
                t = w.strip()
                if t and t not in seen:
                    seen.add(t)
                    clean_words.append(t)
            clean_prefix = (prefix or "").strip()
            if clean_prefix and clean_words:
                body_lines = [f"{clean_prefix}：{', '.join(clean_words)}"]
            elif clean_words:
                body_lines = [", ".join(clean_words)]
            elif clean_prefix:
                body_lines = [clean_prefix]
            else:
                body_lines = []

        content = "\n".join(comments + body_lines) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".txt.tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(self.path)
        self._mtime = None
        self.get()
        return self.parse_structured()


def _resolve_device(torch, requested: str) -> str:
    req = requested.strip().lower()
    if req and req != "auto":
        return requested.strip()
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_dtype(torch, requested: str, device: str):
    req = requested.strip().lower()
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if req in mapping:
        return mapping[req]
    if req and req != "auto":
        raise ValueError(f"unsupported VOICE_ASR_DTYPE: {requested}")
    return torch.bfloat16 if device.startswith(("cuda", "mps")) else torch.float32


class Engine:
    def __init__(self):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self.torch = torch
        self.device = _resolve_device(torch, S.device)
        dtype = _resolve_dtype(torch, S.dtype, self.device)
        self.dtype = str(dtype).replace("torch.", "")

        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(S.model_id, revision=S.model_revision)
        if self.device.startswith("cuda"):
            self.model = AutoModelForMultimodalLM.from_pretrained(
                S.model_id, revision=S.model_revision, dtype=dtype, device_map=self.device)
        else:
            self.model = AutoModelForMultimodalLM.from_pretrained(
                S.model_id, revision=S.model_revision, dtype=dtype).to(self.device)
        self.model.eval()
        self.lock = threading.Lock()
        log.info("model %s loaded on %s (%s) in %.1fs", S.model_id, self.device, self.dtype, time.time() - t0)

    def transcribe(self, audio: np.ndarray, language: str, prompt: str, non_blocking: bool = False) -> str | None:
        torch = self.torch
        if not self.lock.acquire(blocking=not non_blocking):
            return None
        try:
            kw = {"audio": audio}
            if language:
                kw["language"] = language
            if prompt:
                kw["prompt"] = prompt
            with torch.inference_mode():
                inputs = self.processor.apply_transcription_request(**kw).to(self.model.device, self.model.dtype)
                out = self.model.generate(**inputs, max_new_tokens=S.max_new_tokens, do_sample=False)
                gen = out[:, inputs["input_ids"].shape[1]:]
                text = self.processor.decode(gen, return_format="transcription_only")[0]
            return text.strip()
        finally:
            self.lock.release()


context = ContextFile(S.context_file)
engine: Engine | None = None
corpus_lock = threading.Lock()


def _load_engine() -> None:
    global engine
    engine = Engine()
    if S.warmup:
        t = time.time()
        rng = np.random.default_rng(0)
        engine.transcribe((rng.standard_normal(TARGET_SR) * 0.01).astype(np.float32), S.language, "")
        log.info("warm-up done in %.2fs", time.time() - t)
    context.get()


@asynccontextmanager
async def lifespan(_app):
    _load_engine()
    yield


app = FastAPI(title="voice-asr", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)


def _save_corpus(req_id: str, now: dt.datetime, audio: np.ndarray, record: dict) -> None:
    day = S.corpus_dir / now.strftime("%Y-%m-%d")
    day.mkdir(parents=True, exist_ok=True)
    ext = "wav" if S.corpus_format == "wav" else "flac"
    name = f"{now.strftime('%H%M%S_%f')[:-3]}_{req_id}.{ext}"
    sf.write(day / name, audio, TARGET_SR, subtype="PCM_16")
    record["audio"] = f"{day.name}/{name}"
    with corpus_lock, open(day / "records.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _respond(text: str, fmt: str, extra: dict):
    if fmt == "text":
        return PlainTextResponse(text)
    if fmt == "verbose_json":
        return JSONResponse({"text": text, "task": "transcribe", **extra})
    return JSONResponse({"text": text})


def _norm_echo(s: str) -> str:
    return "".join(
        ch.lower()
        for ch in s
        if not unicodedata.category(ch).startswith(("P", "S", "Z")) and not ch.isspace()
    )


def _is_prompt_echo(text: str, ctx: str) -> bool:
    norm_ctx = _norm_echo(ctx)
    norm_text = _norm_echo(text)
    if len(norm_ctx) < 6 or not norm_text:
        return False
    if norm_ctx in norm_text:
        return True
    if len(norm_text) >= 8 and norm_text in norm_ctx:
        return True
    tokens = []
    seen = set()
    for raw_tok in re.split(r"[\s,，:：]+", ctx):
        nt = _norm_echo(raw_tok)
        if len(nt) >= 2 and nt not in seen:
            seen.add(nt)
            tokens.append(nt)
    matched = [tok for tok in tokens if tok in norm_text]
    if len(matched) >= 4:
        matched_chars = sum(len(tok) for tok in matched)
        if matched_chars >= 0.6 * len(norm_text):
            return True
    return False


@app.get("/health")
def health():
    cfg = config_store.get()
    return {"status": "ok" if engine else "loading", "model": S.model_id,
            "device": engine.device if engine else S.device,
            "dtype": engine.dtype if engine else S.dtype,
            "context": context.get(), "save_corpus": cfg["save_corpus"]}


@app.get("/api/status")
def api_status():
    cfg = config_store.get()
    return {
        "status": "ok" if engine else "loading",
        "model": S.model_id,
        "device": engine.device if engine else S.device,
        "dtype": engine.dtype if engine else S.dtype,
        "port": S.port,
        "uptime_s": round(time.time() - START_TIME, 1),
        "config": cfg,
        "context": context.parse_structured(),
    }


@app.get("/api/config")
def api_get_config():
    return config_store.get()


@app.put("/api/config")
def api_put_config(payload: dict = Body(...)):
    try:
        return config_store.update(payload)
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, f"invalid config: {exc}") from exc


@app.get("/api/context")
def api_get_context():
    return context.parse_structured()


@app.put("/api/context")
def api_put_context(payload: dict = Body(...)):
    raw = payload.get("raw")
    prefix = payload.get("prefix")
    words = payload.get("words")
    if words is not None and not isinstance(words, list):
        raise HTTPException(400, "words must be a list of strings")
    return context.save_structured(prefix=prefix, words=words, raw=raw)


@app.get("/api/history")
def api_history(limit: int = Query(20, ge=1, le=100)):
    items = []
    if S.corpus_dir.is_dir():
        day_dirs = sorted((p for p in S.corpus_dir.iterdir() if p.is_dir()), reverse=True)
        for day in day_dirs:
            rec_file = day / "records.jsonl"
            if not rec_file.is_file():
                continue
            lines = rec_file.read_text(encoding="utf-8").splitlines()
            for ln in reversed(lines):
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                items.append({
                    "id": rec.get("id", ""),
                    "timestamp": rec.get("timestamp", ""),
                    "duration_s": rec.get("duration_s", 0),
                    "text": rec.get("text", ""),
                    "latency_ms": rec.get("latency_ms", {}),
                    "voiced_rms_dbfs": rec.get("voiced_rms_dbfs"),
                    "gain_db": rec.get("gain_db"),
                    "language": rec.get("language", ""),
                })
                if len(items) >= limit:
                    return {"items": items}
    return {"items": items}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": S.model_id, "object": "model", "owned_by": "local"}]}


@app.post("/v1/audio/transcriptions")
def transcriptions(
    file: UploadFile = File(...),
    model: str = Form(""),
    language: str = Form(""),
    prompt: str = Form(""),
    response_format: str = Form("json"),
    temperature: str = Form(""),
    interim: str = Form(""),
):
    if engine is None:
        raise HTTPException(503, "model not loaded yet")
    is_interim = interim.strip().lower() in {"1", "true", "yes", "on"}
    cfg = config_store.get()

    t0 = time.perf_counter()
    now = dt.datetime.now().astimezone()
    req_id = uuid.uuid4().hex[:8]
    raw = file.file.read()
    try:
        audio = decode_to_16k_mono(raw) if raw else np.zeros(0, dtype=np.float32)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"cannot decode audio: {exc}") from exc
    t_dec = time.perf_counter()
    duration = audio.size / TARGET_SR
    lang = LANG_MAP.get(language.strip().lower(), language.strip()) if language.strip() else cfg["language"]
    ctx = " ".join(p for p in (context.get(), prompt.strip()) if p)

    target_dbfs = cfg["target_dbfs"]
    floor_dbfs = cfg["floor_dbfs"]
    _, n_voiced = voiced_stats(audio, floor_dbfs)
    active_s, max_run_s = speech_activity(audio, floor_dbfs)
    skipped = None
    if duration < S.min_duration_s:
        skipped = "too_short"
    elif n_voiced / TARGET_SR < S.min_voiced_s or active_s < S.min_voiced_s or max_run_s < 0.08:
        skipped = "silent"

    rms_db = gain_db = None
    if skipped:
        text = ""
    else:
        norm, rms_db, gain_db = normalize_level(audio, target_dbfs, floor_dbfs, max_gain_db=30.0)
        text = engine.transcribe(norm, lang, ctx, non_blocking=is_interim)
        if text is None:
            return JSONResponse({"text": "", "interim": True, "busy": True})
        if _is_prompt_echo(text, ctx):
            log.info("[%s]%s suppressed prompt echo: %s", req_id, " [interim]" if is_interim else "", text)
            text = ""
            skipped = "prompt_echo"
    t_end = time.perf_counter()
    lat = {"decode_ms": round((t_dec - t0) * 1000, 1), "infer_ms": round((t_end - t_dec) * 1000, 1),
           "total_ms": round((t_end - t0) * 1000, 1)}
    log.info("[%s]%s %.2fs audio -> %.0f ms%s: %s", req_id, " [interim]" if is_interim else "",
             duration, lat["total_ms"], f" ({skipped})" if skipped else "", text)

    if cfg["save_corpus"] and not skipped and not is_interim:
        record = {"id": req_id, "timestamp": now.isoformat(timespec="milliseconds"), "audio": None,
                  "duration_s": round(duration, 3), "text": text, "corrected_text": "",
                  "latency_ms": lat, "language": lang, "prompt": ctx, "voiced_rms_dbfs": round(rms_db, 1),
                  "gain_db": round(gain_db, 1), "model": S.model_id,
                  "client": {"model": model, "language": language, "prompt": prompt}}
        try:
            _save_corpus(req_id, now, audio, record)
        except Exception:  # corpus must never break dictation
            log.exception("failed to save corpus record")

    return _respond(text, response_format, {"language": lang, "duration": round(duration, 3),
                                            "latency_ms": lat, "skipped": skipped, "interim": is_interim})


UI_DIST = HERE / "ui" / "dist"
if UI_DIST.is_dir():
    @app.get("/", include_in_schema=False)
    def root_redirect():
        return RedirectResponse(url="/ui/")

    app.mount("/ui", StaticFiles(directory=str(UI_DIST), html=True), name="ui")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=S.host, port=S.port, log_level="info")

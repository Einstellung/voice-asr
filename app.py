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
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from audio_utils import TARGET_SR, decode_to_16k_mono, normalize_level, voiced_stats
from corrector import (
    CloudCorrector,
    CorrectionResult,
    CorrectorConfig,
    Pass1Decode,
    extract_pass1_hints,
)
from hotwords import (
    DEFAULT_WINDOW_CLASSES,
    DynamicHotwordConfig,
    DynamicHotwordResolver,
    HotwordResolution,
    compose_prompt,
)
from lora_utils import merge_lora_dir

HERE = Path(__file__).resolve().parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    return default if v is None else v.strip().lower() in {"1", "true", "yes", "on"}


DEFAULT_MODEL_ID = "Qwen/Qwen3-ASR-1.7B-hf"
DEFAULT_MODEL_REVISION = "bcd2b5b7f32b480ab5790554cfa8347f246a14f3"


def resolve_model_revision(model_id: str, env_revision: str | None) -> str:
    """Return explicit revision if set, default revision for the pinned base model, else empty."""
    if env_revision is not None:
        return env_revision.strip()
    return DEFAULT_MODEL_REVISION if model_id == DEFAULT_MODEL_ID else ""


class Settings:
    host = _env("VOICE_ASR_HOST", "127.0.0.1")
    port = int(_env("VOICE_ASR_PORT", "8765"))
    model_id = _env("VOICE_ASR_MODEL", DEFAULT_MODEL_ID)
    model_revision = resolve_model_revision(model_id, os.environ.get("VOICE_ASR_MODEL_REVISION"))
    lora_dir = Path(v).expanduser() if (v := _env("VOICE_ASR_LORA_DIR", "").strip()) else None
    device = _env("VOICE_ASR_DEVICE", "cuda:0")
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
    cache_slack_mb = float(_env("VOICE_ASR_CACHE_SLACK_MB", "512"))
    dynamic_hotwords = _env_bool("VOICE_ASR_DYNAMIC_HOTWORDS", True)
    dynamic_ttl_s = float(_env("VOICE_ASR_DYNAMIC_TTL_S", "900"))
    dynamic_max_terms = int(_env("VOICE_ASR_DYNAMIC_MAX_TERMS", "20"))
    dynamic_max_chars = int(_env("VOICE_ASR_DYNAMIC_MAX_CHARS", "140"))
    dynamic_sources = tuple(
        s.strip().lower() for s in _env("VOICE_ASR_DYNAMIC_SOURCES", "antigravity,claude,codex").split(",") if s.strip()
    )
    dynamic_window_classes = tuple(
        s.strip().lower()
        for s in _env("VOICE_ASR_DYNAMIC_WINDOW_CLASSES", ",".join(DEFAULT_WINDOW_CLASSES)).split(",")
        if s.strip()
    )
    corrector_enabled = _env_bool("VOICE_ASR_CORRECTOR", False)
    corrector_base_url = _env("VOICE_ASR_CORRECTOR_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
    corrector_model = _env("VOICE_ASR_CORRECTOR_MODEL", "deepseek-flash")
    corrector_api_key = _env("VOICE_ASR_CORRECTOR_API_KEY", "").strip() or (
        _env("DEEPSEEK_API_KEY", "").strip() if "deepseek.com" in corrector_base_url else ""
    )
    corrector_thinking_disabled = _env_bool("VOICE_ASR_CORRECTOR_THINKING_DISABLED", True)
    corrector_extra_body = _env("VOICE_ASR_CORRECTOR_EXTRA_BODY", "").strip()
    corrector_min_prob_gate = float(_env("VOICE_ASR_CORRECTOR_MIN_PROB_GATE", "0.75"))
    corrector_timeout_s = float(_env("VOICE_ASR_CORRECTOR_TIMEOUT_S", "3.0"))
    corrector_max_tokens = int(_env("VOICE_ASR_CORRECTOR_MAX_TOKENS", "128"))
    corrector_direct = _env_bool("VOICE_ASR_CORRECTOR_DIRECT", True)
    corrector_history_turns = int(_env("VOICE_ASR_CORRECTOR_HISTORY_TURNS", "3"))
    corrector_history_ttl_s = float(_env("VOICE_ASR_CORRECTOR_HISTORY_TTL_S", "300"))
    corrector_conf_thresh = float(_env("VOICE_ASR_CORRECTOR_CONF_THRESH", "0.85"))


S = Settings()
log = logging.getLogger("voice-asr")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# OpenAI-style ISO codes -> Qwen3-ASR language names
LANG_MAP = {"zh": "Chinese", "zh-cn": "Chinese", "cmn": "Chinese", "en": "English", "yue": "Cantonese",
            "ja": "Japanese", "ko": "Korean", "auto": ""}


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


class Engine:
    def __init__(self):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self.torch = torch
        t0 = time.time()
        rev = S.model_revision.strip() or None
        self.processor = AutoProcessor.from_pretrained(S.model_id, revision=rev)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            S.model_id, revision=rev, dtype=torch.bfloat16, device_map=S.device)
        if S.lora_dir:
            t_lora = time.time()
            merged = merge_lora_dir(self.model, S.lora_dir)
            if self.model.device.type == "cuda":
                torch.cuda.empty_cache()
            log.info("merged LoRA from %s (%s) in %.2fs", S.lora_dir, merged, time.time() - t_lora)
        self.model.eval()
        self.lock = threading.Lock()
        # All CUDA work runs on this one thread: every thread that touches CUDA gets its own cuBLAS
        # handle and workspace (~16 MB each) that empty_cache() cannot reclaim.
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-infer")
        self.cuda = self.model.device.type == "cuda"
        # Reserved VRAM after warm-up. PyTorch's caching allocator keeps blocks from the longest
        # utterance seen so far; once reserved drifts past this baseline + slack we hand them back.
        self.reserved_baseline: int | None = None
        log.info("model %s loaded in %.1fs", S.model_id, time.time() - t0)

    def memory_mb(self) -> dict:
        if not self.cuda:
            return {}
        dev = self.model.device
        return {"allocated_mb": round(self.torch.cuda.memory_allocated(dev) / 2**20),
                "reserved_mb": round(self.torch.cuda.memory_reserved(dev) / 2**20)}

    def _prepare_inputs(self, audio: np.ndarray, language: str, prompt: str):
        kw: dict = {"audio": audio}
        if language:
            kw["language"] = language
        if prompt:
            kw["prompt"] = prompt
        return self.processor.apply_transcription_request(**kw).to(self.model.device, self.model.dtype)

    def transcribe(self, audio: np.ndarray, language: str, prompt: str) -> tuple[str, tuple[int, int] | None]:
        """Return (text, released) where released is (reserved MB before, after) if the cache was emptied."""
        return self.pool.submit(self._transcribe, audio, language, prompt).result()

    def _transcribe(self, audio: np.ndarray, language: str, prompt: str) -> tuple[str, tuple[int, int] | None]:
        torch = self.torch
        with self.lock, torch.inference_mode():
            inputs = self._prepare_inputs(audio, language, prompt)
            out = self.model.generate(**inputs, max_new_tokens=S.max_new_tokens, do_sample=False)
            gen = out[:, inputs["input_ids"].shape[1]:]
            text = self.processor.decode(gen, return_format="transcription_only")[0]
            del out
            released = self._release_cache()
        return text.strip(), released

    def transcribe_with_hints(
        self,
        audio: np.ndarray,
        language: str,
        prompt: str,
        conf_thresh: float = 0.85,
    ) -> tuple[Pass1Decode, tuple[int, int] | None]:
        """Return (Pass1Decode, released) with token-level low-confidence spans for second-stage correction."""
        return self.pool.submit(self._transcribe_with_hints, audio, language, prompt, conf_thresh).result()

    def _transcribe_with_hints(
        self,
        audio: np.ndarray,
        language: str,
        prompt: str,
        conf_thresh: float,
    ) -> tuple[Pass1Decode, tuple[int, int] | None]:
        torch = self.torch
        with self.lock, torch.inference_mode():
            inputs = self._prepare_inputs(audio, language, prompt)
            plen = int(inputs["input_ids"].shape[1])
            out = self.model.generate(
                **inputs,
                max_new_tokens=S.max_new_tokens,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
            )
            pass1 = extract_pass1_hints(out.sequences, out.scores, plen, self.processor, conf_thresh=conf_thresh)
            del out
            released = self._release_cache()
        return pass1, released

    def _release_cache(self) -> tuple[int, int] | None:
        if not self.cuda or self.reserved_baseline is None:
            return None
        cuda, dev = self.torch.cuda, self.model.device
        before = cuda.memory_reserved(dev)
        if before - self.reserved_baseline <= S.cache_slack_mb * 2**20:
            return None
        cuda.empty_cache()
        return round(before / 2**20), round(cuda.memory_reserved(dev) / 2**20)


context = ContextFile(S.context_file)
dynamic_resolver = DynamicHotwordResolver(
    DynamicHotwordConfig(
        enabled=S.dynamic_hotwords,
        ttl_s=S.dynamic_ttl_s,
        max_terms=S.dynamic_max_terms,
        max_chars=S.dynamic_max_chars,
        sources=S.dynamic_sources,
        window_classes=S.dynamic_window_classes,
    )
)
engine: Engine | None = None
corrector = CloudCorrector(
    CorrectorConfig(
        enabled=S.corrector_enabled,
        api_key=S.corrector_api_key,
        base_url=S.corrector_base_url,
        model=S.corrector_model,
        thinking_disabled=S.corrector_thinking_disabled,
        extra_body_json=S.corrector_extra_body,
        min_prob_gate=S.corrector_min_prob_gate,
        timeout_s=S.corrector_timeout_s,
        max_tokens=S.corrector_max_tokens,
        direct=S.corrector_direct,
        history_max_turns=S.corrector_history_turns,
        history_ttl_s=S.corrector_history_ttl_s,
    )
)
corpus_lock = threading.Lock()


def _resolve_request_prompt(client_prompt: str = "") -> HotwordResolution:
    static_ctx = context.get()
    try:
        return dynamic_resolver.resolve(static_context=static_ctx, client_prompt=client_prompt)
    except Exception as exc:  # noqa: BLE001
        log.warning("dynamic hotword resolution failed, falling back to static context: %s", exc)
        return HotwordResolution(
            terms=[],
            prompt=compose_prompt(static_ctx, [], client_prompt),
            match_reason="fallback_error",
        )


def _load_engine() -> None:
    global engine
    engine = Engine()
    if S.warmup:
        t = time.time()
        rng = np.random.default_rng(0)
        engine.transcribe((rng.standard_normal(TARGET_SR) * 0.01).astype(np.float32), S.language, "")
        log.info("warm-up done in %.2fs", time.time() - t)
    if engine.cuda:
        engine.reserved_baseline = engine.torch.cuda.memory_reserved(engine.model.device)
        log.info("VRAM after warm-up: %s", engine.memory_mb())
    context.get()


@asynccontextmanager
async def lifespan(_app):
    _load_engine()
    try:
        yield
    finally:
        corrector.close()


app = FastAPI(title="voice-asr", version="0.1.0", lifespan=lifespan)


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


@app.get("/health")
def health():
    return {"status": "ok" if engine else "loading", "model": S.model_id,
            **({"lora": S.lora_dir.name} if S.lora_dir else {}),
            "context": context.get(), "dynamic_hotwords": S.dynamic_hotwords,
            "dynamic_ttl_s": S.dynamic_ttl_s, "save_corpus": S.save_corpus,
            "corrector": corrector.health_info(),
            **(engine.memory_mb() if engine else {})}


@app.get("/hotwords")
def hotwords():
    res = _resolve_request_prompt("")
    return {"static_context": context.get(), "prompt": res.prompt, **res.to_metadata()}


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
):
    if engine is None:
        raise HTTPException(503, "model not loaded yet")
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
    lang = LANG_MAP.get(language.strip().lower(), language.strip()) if language.strip() else S.language
    ctx = compose_prompt(context.get(), [], prompt)

    _, n_voiced = voiced_stats(audio, S.floor_dbfs)
    skipped = None
    if duration < S.min_duration_s:
        skipped = "too_short"
    elif n_voiced / TARGET_SR < S.min_voiced_s:
        skipped = "silent"

    rms_db = gain_db = released = None
    dyn: HotwordResolution | None = None
    corr: CorrectionResult | None = None
    t_inf0 = t_inf1 = t_dec
    if skipped:
        text = ""
    else:
        dyn = _resolve_request_prompt(prompt)
        ctx = dyn.prompt
        norm, rms_db, gain_db = normalize_level(audio, S.target_dbfs, S.floor_dbfs)
        if corrector.is_active():
            t_inf0 = time.perf_counter()
            pass1, released = engine.transcribe_with_hints(norm, lang, ctx, conf_thresh=S.corrector_conf_thresh)
            t_inf1 = time.perf_counter()
            corr = corrector.correct(pass1, glossary=ctx)
            text = corr.text
        else:
            t_inf0 = time.perf_counter()
            text, released = engine.transcribe(norm, lang, ctx)
            t_inf1 = time.perf_counter()
    t_end = time.perf_counter()
    lat = {"decode_ms": round((t_dec - t0) * 1000, 1),
           **({"dyn_ms": dyn.resolve_ms} if dyn is not None else {}),
           "infer_ms": round((t_inf1 - t_inf0) * 1000, 1) if not skipped else 0.0,
           **({"corrector_ms": corr.corrector_ms} if corr is not None else {}),
           "total_ms": round((t_end - t0) * 1000, 1)}
    dyn_tag = ""
    if dyn is not None:
        if dyn.terms:
            cid_short = (dyn.conv_id or "")[:8]
            dyn_tag = (
                f" [dyn: {dyn.source}/{cid_short} {dyn.match_reason} "
                f"{dyn.age_s}s {len(dyn.terms)}terms {dyn.resolve_ms}ms]"
            )
        else:
            dyn_tag = f" [dyn: {dyn.match_reason}]"
    corr_tag = ""
    if corr is not None:
        if corr.status == "corrected":
            n_acc = sum(1 for a in corr.audits if a.get("accepted"))
            corr_tag = f" [corr: corrected {corr.corrector_ms:.0f}ms min_p={corr.min_prob:.2f} {n_acc}edits]"
        elif corr.corrector_ms > 0:
            corr_tag = f" [corr: {corr.status} {corr.corrector_ms:.0f}ms min_p={corr.min_prob:.2f}]"
        else:
            corr_tag = f" [corr: {corr.status} min_p={corr.min_prob:.2f}]"
    log.info("[%s] %.2fs audio -> %.0f ms%s%s%s%s: %s", req_id, duration, lat["total_ms"],
             f" ({skipped})" if skipped else "", dyn_tag, corr_tag,
             f" [cache released: reserved {released[0]} -> {released[1]} MB]" if released else "", text)

    if S.save_corpus and not skipped:
        record = {"id": req_id, "timestamp": now.isoformat(timespec="milliseconds"), "audio": None,
                  "duration_s": round(duration, 3), "text": text, "corrected_text": "",
                  **({"raw_text": corr.raw_text, "correction": corr.to_metadata()} if corr is not None else {}),
                  "latency_ms": lat, "language": lang, "prompt": ctx, "voiced_rms_dbfs": round(rms_db, 1),
                  "gain_db": round(gain_db, 1), "model": S.model_id,
                  **({"lora": S.lora_dir.name} if S.lora_dir else {}),
                  **({"dynamic_context": dyn.to_metadata()} if dyn is not None else {}),
                  "client": {"model": model, "language": language, "prompt": prompt}}
        try:
            _save_corpus(req_id, now, audio, record)
        except Exception:  # corpus must never break dictation
            log.exception("failed to save corpus record")

    return _respond(text, response_format, {"language": lang, "duration": round(duration, 3),
                                            "latency_ms": lat, "skipped": skipped,
                                            **({"dynamic_context": dyn.to_metadata()} if dyn is not None else {}),
                                            **({"correction": corr.to_metadata()} if corr is not None else {})})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=S.host, port=S.port, log_level="info")

"""Optional cloud second-stage ASR error corrector with Pass-1 hints and pinyin guardrail."""
from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
import unicodedata
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx
from pypinyin import Style, lazy_pinyin

log = logging.getLogger("voice-asr")

FUNCTION_WORDS: frozenset[str] = frozenset({
    "的", "得", "地", "了", "是", "在", "再", "也", "就", "都", "要", "有",
    "他", "它", "她", "你", "我", "这", "那", "啊", "呀", "吧", "呢", "嘛",
    "呃", "嗯", "一", "不", "和", "与", "还", "会", "到", "去", "来", "给",
    "把", "被", "让",
})

HINT_HEADER = (
    "声学备选参考（注意：原句绝大多数词本来就是正确的，以下仅列出极少数低置信片段供核对，"
    "原句通顺时切勿为了迎合备选而修改）："
)

SYSTEM_PROMPT = """你是中文/中英混合语音识别（ASR）同音与近音错别字校对专家。
原则：原句绝大多数内容本来就是正确的；只有当原句中存在**明显语义不通、违背常识或与领域词表不符的同音/近音错别字**时，才输出替换规则。
输出格式：每行一条 `原错词->正确词`（原错词必须是原文连续出现的2-6字短语以便唯一定位）。若全句没有确凿错别字，只输出一个字：`无`
严禁删改口语词/语气词/代词（呃、嗯、那个、就是、然后、他/它、的/地/得、在/再），严禁改写同义词，严禁输出任何解释。"""

FEW_SHOT_TURNS: tuple[tuple[str, str], ...] = (
    (
        "待校对：其实这个接口风案还行，就是暂时没有办法见容旧版本。\n\n"
        f"{HINT_HEADER}\n"
        "「接口[风]案还」(置信度0.42, 备选: 方 0.35 / 分 0.09)",
        "风案->方案\n见容->兼容",
    ),
    (
        "领域常用词参考：显卡, 吞吐量, Docker\n\n"
        "待校对：我刚刚在先卡上测了一下吞土量。\n\n"
        f"{HINT_HEADER}\n"
        "「刚在[先卡]上测」(置信度0.38, 备选: 显卡 0.28 / 线卡 0.14)",
        "先卡->显卡\n吞土->吞吐",
    ),
    (
        "待校对：你把那段总结再精简一下，不要写得那么罗嗦，明摆着不和逻辑嘛。",
        "不和逻辑->不合逻辑",
    ),
    (
        "待校对：你帮我把那个文件发过来一下吧，我等会儿看看。\n\n"
        f"{HINT_HEADER}\n"
        "「会儿[看]看。」(置信度0.58, 备选: 干 0.21 / 砍 0.08)",
        "无",
    ),
    (
        "待校对：嗯，那个昨天下午我去超市买了点苹果，感觉价格稍微有点贵吧。",
        "无",
    ),
)

_GLOSSARY_LABEL_RE = re.compile(r"(?:^|[；;。\s])[\u4e00-\u9fffA-Za-z0-9_]{1,12}[：:]")


@dataclass(frozen=True)
class CorrectorConfig:
    enabled: bool = False
    api_key: str = ""
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-flash"
    thinking_disabled: bool = True
    extra_body_json: str = ""
    min_prob_gate: float = 0.75
    timeout_s: float = 3.0
    max_tokens: int = 128
    direct: bool = True
    history_max_turns: int = 3
    history_ttl_s: float = 300.0
    min_text_chars: int = 4


@dataclass
class Pass1Decode:
    text: str
    min_prob: float = 1.0
    mean_logp: float = 0.0
    low_conf_spans: list[dict] = field(default_factory=list)


@dataclass
class CorrectionResult:
    text: str
    raw_text: str
    status: str
    audits: list[dict] = field(default_factory=list)
    min_prob: float = 1.0
    n_low_conf_spans: int = 0
    corrector_ms: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None

    def to_metadata(self) -> dict:
        data = {
            "status": self.status,
            "changed": self.text != self.raw_text,
            "min_prob": self.min_prob,
            "n_low_conf_spans": self.n_low_conf_spans,
            "corrector_ms": self.corrector_ms,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "audits": self.audits,
        }
        if self.error is not None:
            data["error"] = self.error
        return data


def is_punct_or_ws(s: str) -> bool:
    if not s or not s.strip():
        return True
    for ch in s:
        if not unicodedata.category(ch).startswith(("P", "Z", "C")):
            return False
    return True


def strip_punct(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[^\w]+", "", s)
    return s.replace("_", "")


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for ca in a:
        cur = [prev[0] + 1]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def extract_glossary_terms(glossary_text: str) -> list[str]:
    if not glossary_text:
        return []
    cleaned = glossary_text
    for prefix in ("当前上下文热词：", "上下文热词：", "英文词：", "中文词："):
        cleaned = cleaned.replace(prefix, "，")
    cleaned = _GLOSSARY_LABEL_RE.sub("，", cleaned)
    parts = re.split(r"[,，;；、\n]+", cleaned)
    return [p.strip() for p in parts if len(p.strip()) >= 2]


def normalize_syllable(syl: str) -> str:
    syl = syl.lower()
    if syl.startswith("zh"):
        syl = "z" + syl[2:]
    elif syl.startswith("ch"):
        syl = "c" + syl[2:]
    elif syl.startswith("sh"):
        syl = "s" + syl[2:]
    elif syl.startswith(("t", "p", "k", "q", "c", "l", "h")):
        mp = {"t": "d", "p": "b", "k": "g", "q": "j", "c": "z", "l": "n", "h": "f"}
        syl = mp[syl[0]] + syl[1:]
    for a, b in (
        ("iang", "ian"),
        ("uang", "uan"),
        ("eng", "en"),
        ("ing", "in"),
        ("ang", "an"),
        ("ong", "un"),
    ):
        if syl.endswith(a):
            syl = syl[: -len(a)] + b
            break
    return syl.replace("v", "u")


def fuzzy_pinyin_syllables(text: str) -> list[str]:
    s = strip_punct(text)
    if not s:
        return []
    return [normalize_syllable(syl) for syl in lazy_pinyin(s, style=Style.NORMAL, errors=lambda x: list(x))]


def fuzzy_pinyin_str(text: str) -> str:
    return "".join(fuzzy_pinyin_syllables(text))


def format_v3_user_prompt(
    draft: str,
    glossary: str = "",
    history: list[str] | None = None,
    low_conf_spans: list[dict] | None = None,
) -> str:
    sections = []
    if glossary:
        sections.append(f"领域常用词参考：{glossary}")
    if history:
        hist_lines = [f"- {h}" for h in history if h]
        if hist_lines:
            sections.append("近期对话上下文（仅供参考语境）：\n" + "\n".join(hist_lines))

    sections.append(f"待校对：{draft}")

    filtered_hints = []
    for sp in sorted(low_conf_spans or [], key=lambda x: x.get("p", 1.0)):
        if sp.get("p", 1.0) >= 0.72:
            continue
        chosen = sp.get("chosen", "")
        chosen_clean = strip_punct(chosen)
        if not chosen_clean or chosen_clean in FUNCTION_WORDS:
            continue
        alts = [
            a for a in sp.get("alts", [])
            if a.get("p", 0.0) >= 0.05 and strip_punct(a.get("tok", "")) not in ("", chosen_clean)
        ][:3]
        if not alts:
            continue
        alt_str = " / ".join(f"{a['tok']} {a['p']:.2f}" for a in alts)
        filtered_hints.append(
            f"「{sp.get('left_ctx','')}[{chosen}]{sp.get('right_ctx','')}」"
            f"(置信度{sp.get('p', 0.0):.2f}, 备选: {alt_str})"
        )
        if len(filtered_hints) >= 6:
            break

    if filtered_hints:
        sections.append(HINT_HEADER + "\n" + "\n".join(filtered_hints))

    return "\n\n".join(sections)


def build_v3_messages(user_text: str) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for fs_u, fs_a in FEW_SHOT_TURNS:
        msgs.append({"role": "user", "content": fs_u})
        msgs.append({"role": "assistant", "content": fs_a})
    msgs.append({"role": "user", "content": user_text})
    return msgs


def parse_patches(raw_output: str) -> tuple[list[tuple[str, str]], bool]:
    txt = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.S).strip()
    if not txt:
        return [], True
    compact = re.sub(r"[\s`\"'「」【】。,.，!！]+", "", txt)
    if compact in ("无", "无需修改", "无错别字", "没有", "没有错别字", "无误"):
        return [], False

    patches: list[tuple[str, str]] = []
    bad_lines = 0
    for ln in [x.strip() for x in txt.splitlines() if x.strip()]:
        clean_ln = re.sub(r"^(?:\d+[.)、]\s*|[-*•]\s*)", "", ln).strip().strip("`")
        if clean_ln in ("无", "无需修改", "无错别字"):
            continue
        sep = "->" if "->" in clean_ln else ("→" if "→" in clean_ln else None)
        if not sep:
            bad_lines += 1
            continue
        src, dst = clean_ln.split(sep, 1)
        src = src.strip().strip("`'\"「」[]")
        dst = re.sub(r"[（(](?:原为|注|解释|说明)[^）)]*[）)]$", "", dst).strip().strip("`'\"「」[]")
        if src and dst and src != dst:
            patches.append((src, dst))
        elif src == dst:
            continue
        else:
            bad_lines += 1

    is_malformed = (len(patches) == 0 and bad_lines > 0) or (bad_lines > len(patches) and bad_lines >= 2)
    return patches, is_malformed


def trim_common_fix(src: str, dst: str) -> tuple[int, int, str, str]:
    lead = 0
    while lead < len(src) and lead < len(dst) and src[lead] == dst[lead]:
        lead += 1
    tail = 0
    while (
        tail < (len(src) - lead)
        and tail < (len(dst) - lead)
        and src[len(src) - 1 - tail] == dst[len(dst) - 1 - tail]
    ):
        tail += 1
    return lead, tail, src[lead:len(src) - tail], dst[lead:len(dst) - tail]


def find_best_span(draft: str, src: str, used: list[tuple[int, int]], low_conf_spans: list[dict]) -> int:
    start = 0
    candidates = []
    while True:
        idx = draft.find(src, start)
        if idx == -1:
            break
        end = idx + len(src)
        if not any(max(idx, us) < min(end, ue) for us, ue in used):
            overlaps = any(
                max(idx, int(sp.get("start", -1))) < min(end, int(sp.get("end", -1)))
                for sp in low_conf_spans
            )
            candidates.append((0 if overlaps else 1, idx))
        start = idx + 1
    if not candidates:
        return -1
    candidates.sort()
    return candidates[0][1]


def apply_patches(
    draft: str,
    patches: list[tuple[str, str]],
    low_conf_spans: list[dict],
    glossary_terms: list[str],
) -> tuple[str, str, list[dict]]:
    if not patches:
        return draft, draft, []

    glossary_lower = [t.lower() for t in glossary_terms]
    raw_edits: list[tuple[int, int, str]] = []
    guard_edits: list[tuple[int, int, str]] = []
    used_raw: list[tuple[int, int]] = []
    used_guard: list[tuple[int, int]] = []
    audits: list[dict] = []

    for src, dst in patches:
        pos = find_best_span(draft, src, used_raw, low_conf_spans)
        if pos == -1:
            audits.append({"src": src, "dst": dst, "accepted": False, "reason": "src_not_found"})
            continue

        used_raw.append((pos, pos + len(src)))
        raw_edits.append((pos, pos + len(src), dst))

        lead, _, core_src, core_dst = trim_common_fix(src, dst)
        ci1 = pos + lead
        ci2 = ci1 + len(core_src)

        src_clean = strip_punct(core_src)
        dst_clean = strip_punct(core_dst)
        if not core_dst or not dst_clean or src_clean == dst_clean:
            audits.append({
                "src": src, "dst": dst, "core_src": core_src, "core_dst": core_dst,
                "accepted": False, "reason": "empty_or_punct_only",
            })
            continue

        ctx_src = draft[max(0, ci1 - 4):min(len(draft), ci2 + 4)]
        ctx_dst = draft[max(0, ci1 - 4):ci1] + core_dst + draft[ci2:min(len(draft), ci2 + 4)]
        ctx_src_lower = ctx_src.lower()
        ctx_dst_lower = ctx_dst.lower()
        full_glossary_hit = any(
            term in ctx_dst_lower and term not in ctx_src_lower
            for term in glossary_lower
        )

        if len(src_clean) == 1 and src_clean in FUNCTION_WORDS and not full_glossary_hit:
            audits.append({
                "src": src, "dst": dst, "core_src": core_src, "core_dst": core_dst,
                "accepted": False, "reason": "reject_function_word",
            })
            continue

        is_en_glossary = full_glossary_hit and bool(re.search(r"[a-z]", dst_clean))
        max_diff = 10 if is_en_glossary else 2
        max_span = 16 if is_en_glossary else 10
        if abs(len(core_dst) - len(core_src)) > max_diff or max(len(core_src), len(core_dst)) > max_span:
            audits.append({
                "src": src, "dst": dst, "core_src": core_src, "core_dst": core_dst,
                "accepted": False, "reason": "span_len_limit",
            })
            continue

        p_src_syls = fuzzy_pinyin_syllables(core_src)
        p_dst_syls = fuzzy_pinyin_syllables(core_dst)
        p_src = "".join(p_src_syls)
        p_dst = "".join(p_dst_syls)
        fuzzy_sim = 1.0 - edit_distance(p_src, p_dst) / max(len(p_src), len(p_dst), 1) if (p_src or p_dst) else 0.0

        if len(src_clean) >= 2 and len(dst_clean) == 1 and fuzzy_sim < 0.75 and not full_glossary_hit:
            audits.append({
                "src": src, "dst": dst, "core_src": core_src, "core_dst": core_dst,
                "accepted": False, "reason": "reject_truncation", "fuzzy_sim": round(fuzzy_sim, 3),
            })
            continue

        overlapping_spans = [
            sp for sp in low_conf_spans
            if max(ci1, int(sp.get("start", -1))) < min(ci2, int(sp.get("end", -1)))
            or max(pos, int(sp.get("start", -1))) < min(pos + len(src), int(sp.get("end", -1)))
        ]
        min_overlap_p = min((sp.get("p", 1.0) for sp in overlapping_spans), default=1.0)

        alt_tokens = set()
        for sp in overlapping_spans:
            for alt in sp.get("alts", []):
                if alt.get("p", 0.0) >= 0.05:
                    tok_s = strip_punct(alt.get("tok", ""))
                    if tok_s:
                        alt_tokens.add(tok_s)
        alt_hit = bool(dst_clean and any((tok in dst_clean or dst_clean in tok) for tok in alt_tokens))

        shared_syllable = bool(set(p_src_syls) & set(p_dst_syls))

        accepted = False
        reason = "low_phonetic_sim"

        en_translit_ok = bool(
            is_en_glossary
            and len(src_clean) >= 1
            and overlapping_spans
            and (fuzzy_sim >= 0.35 or (p_src and dst_clean and p_src[0] == dst_clean[0]))
        )
        zh_glossary_ok = bool(
            full_glossary_hit
            and not is_en_glossary
            and len(src_clean) >= 1
            and (fuzzy_sim >= 0.45 or (overlapping_spans and fuzzy_sim >= 0.25))
        )
        if en_translit_ok or zh_glossary_ok:
            accepted = True
            reason = "glossary_rescue"
        elif overlapping_spans and alt_hit and len(src_clean) >= 1 and fuzzy_sim >= 0.50:
            accepted = True
            reason = "acoustic_topk"
        elif overlapping_spans and len(src_clean) >= 1 and (
            fuzzy_sim >= 0.62 or (len(src_clean) >= 2 and min_overlap_p < 0.65 and shared_syllable)
        ):
            accepted = True
            reason = "lowconf_fuzzy_pinyin"
        elif not overlapping_spans and len(src_clean) >= 1:
            if len(src_clean) == 1 and len(dst_clean) == 1 and fuzzy_sim >= 0.999:
                accepted = True
                reason = "highconf_exact_fuzzy_1char"
            elif max(len(src_clean), len(dst_clean)) >= 2 and fuzzy_sim >= 0.72:
                accepted = True
                reason = "highconf_fuzzy_pinyin"

        if accepted and not any(max(ci1, us) < min(ci2, ue) for us, ue in used_guard):
            used_guard.append((ci1, ci2))
            guard_edits.append((ci1, ci2, core_dst))

        audits.append({
            "src": src,
            "dst": dst,
            "core_src": core_src,
            "core_dst": core_dst,
            "accepted": accepted,
            "reason": reason,
            "fuzzy_sim": round(fuzzy_sim, 3),
            "overlap_lowconf": bool(overlapping_spans),
        })

    def render(base: str, edits: list[tuple[int, int, str]]) -> str:
        if not edits:
            return base
        edits_sorted = sorted(edits, key=lambda x: x[0])
        out = []
        cur = 0
        for s, e, rep in edits_sorted:
            out.append(base[cur:s])
            out.append(rep)
            cur = e
        out.append(base[cur:])
        return "".join(out)

    return render(draft, raw_edits), render(draft, guard_edits), audits


def extract_pass1_hints(
    sequences: Any,
    scores: tuple[Any, ...] | list[Any],
    prompt_len: int,
    processor: Any,
    conf_thresh: float = 0.85,
) -> Pass1Decode:
    """Extract final text, min token probability, and top-5 low-confidence spans for batch=1."""
    import torch

    tok = processor.tokenizer
    stop_ids = set()
    for tid in (
        tok.eos_token_id,
        tok.pad_token_id,
        tok.convert_tokens_to_ids("<|im_end|>"),
        tok.convert_tokens_to_ids("<|endoftext|>"),
    ):
        if tid is not None and tid >= 0:
            stop_ids.add(int(tid))

    marker = tok.encode("<asr_text>", add_special_tokens=False)
    raw_seq = [int(x) for x in sequences[0, prompt_len:].tolist()]
    end_idx = len(raw_seq)
    for idx, tid in enumerate(raw_seq):
        if tid in stop_ids:
            end_idx = idx
            break
    valid_ids = raw_seq[:end_idx]

    full_text = (
        processor.decode(
            sequences[0:1, prompt_len:prompt_len + max(end_idx, 1)],
            return_format="transcription_only",
        )[0].strip()
        if end_idx > 0
        else ""
    )

    t_start = 0
    mlen = len(marker)
    if mlen > 0:
        for j in range(len(valid_ids) - mlen + 1):
            if valid_ids[j:j + mlen] == marker:
                t_start = j + mlen
                break

    trans_ids = valid_ids[t_start:]
    full_trans_decoded = tok.decode(trans_ids, skip_special_tokens=True)

    span_records: list[dict] = []
    pending_ids: list[int] = []
    pending_steps: list[tuple[int, float, list[tuple[int, float]]]] = []
    committed_text = ""
    logps: list[float] = []

    max_score_t = min(end_idx, len(scores))
    for k, tid in enumerate(trans_ids):
        step_idx = t_start + k
        if step_idx >= max_score_t:
            break
        logits = scores[step_idx][0].float()
        probs = torch.softmax(logits, dim=-1)
        p_chosen = float(probs[tid].item())
        logps.append(math.log(max(p_chosen, 1e-12)))
        top_p, top_i = torch.topk(probs, min(5, int(probs.shape[-1])))
        top5 = [(int(ti.item()), float(tp.item())) for tp, ti in zip(top_p, top_i)]

        pending_ids.append(tid)
        pending_steps.append((tid, p_chosen, top5))
        cand_text = tok.decode(pending_ids, skip_special_tokens=True)
        if "\ufffd" in cand_text:
            continue

        span_str = cand_text
        start_char = len(committed_text)
        committed_text += span_str
        end_char = len(committed_text)

        min_step_idx = min(range(len(pending_steps)), key=lambda s_i: pending_steps[s_i][1])
        min_p = pending_steps[min_step_idx][1]
        if min_p < conf_thresh and not is_punct_or_ws(span_str):
            prefix_ids = pending_ids[:min_step_idx]
            suffix_ids = pending_ids[min_step_idx + 1:]
            alts = []
            seen_toks = {span_str}
            for cand_tid, cand_p in pending_steps[min_step_idx][2]:
                if cand_tid in stop_ids or cand_p < 0.03:
                    continue
                alt_str = tok.decode(prefix_ids + [cand_tid] + suffix_ids, skip_special_tokens=True)
                if not alt_str or "\ufffd" in alt_str or alt_str in seen_toks or is_punct_or_ws(alt_str):
                    continue
                seen_toks.add(alt_str)
                alts.append({"tok": alt_str, "p": round(cand_p, 4)})
                if len(alts) >= 4:
                    break
            span_records.append({
                "start": start_char,
                "end": end_char,
                "chosen": span_str,
                "p": round(min_p, 4),
                "alts": alts,
            })

        pending_ids = []
        pending_steps = []

    lead_ws = len(full_trans_decoded) - len(full_trans_decoded.lstrip())
    low_conf_spans = []
    for sp in span_records:
        s_idx = max(0, sp["start"] - lead_ws)
        e_idx = max(s_idx, sp["end"] - lead_ws)
        low_conf_spans.append({
            "start": s_idx,
            "end": e_idx,
            "chosen": sp["chosen"],
            "p": sp["p"],
            "left_ctx": full_text[max(0, s_idx - 4):s_idx],
            "right_ctx": full_text[e_idx:min(len(full_text), e_idx + 4)],
            "alts": sp["alts"],
        })

    min_prob = round(math.exp(min(logps)), 4) if logps else 1.0
    mean_logp = round(sum(logps) / len(logps), 4) if logps else 0.0
    return Pass1Decode(
        text=full_text,
        min_prob=min_prob,
        mean_logp=mean_logp,
        low_conf_spans=low_conf_spans,
    )


class CloudCorrector:
    """Fail-open cloud second-stage corrector with confidence gate and pinyin guardrail."""

    def __init__(self, cfg: CorrectorConfig, client: httpx.Client | None = None):
        self.cfg = cfg
        self._owns_client = client is None
        if client is not None:
            self.client = client
        elif cfg.direct:
            self.client = httpx.Client(trust_env=False, timeout=cfg.timeout_s)
        else:
            proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
            if proxy:
                self.client = httpx.Client(proxy=proxy, trust_env=False, timeout=cfg.timeout_s)
            else:
                self.client = httpx.Client(trust_env=True, timeout=cfg.timeout_s)

        self._history_lock = threading.Lock()
        self._history: deque[tuple[float, str]] = deque()
        self._extra_body: dict[str, Any] = {}
        if cfg.extra_body_json.strip():
            import json

            parsed = json.loads(cfg.extra_body_json)
            if not isinstance(parsed, dict):
                raise ValueError("VOICE_ASR_CORRECTOR_EXTRA_BODY must be a JSON object")
            self._extra_body = parsed

    def is_active(self) -> bool:
        return self.cfg.enabled and bool(self.cfg.api_key.strip())

    def health_info(self) -> dict:
        return {
            "enabled": self.cfg.enabled,
            "active": self.is_active(),
            "model": self.cfg.model,
            "base_url": self.cfg.base_url,
            "min_prob_gate": self.cfg.min_prob_gate,
            "direct": self.cfg.direct,
            "timeout_s": self.cfg.timeout_s,
        }

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def _prune_history_locked(self, now: float) -> None:
        if self.cfg.history_ttl_s > 0:
            cutoff = now - self.cfg.history_ttl_s
            while self._history and self._history[0][0] < cutoff:
                self._history.popleft()
        if self.cfg.history_max_turns <= 0:
            self._history.clear()
        else:
            while len(self._history) > self.cfg.history_max_turns:
                self._history.popleft()

    def get_recent_history(self, now: float | None = None) -> list[str]:
        ts = time.time() if now is None else now
        with self._history_lock:
            self._prune_history_locked(ts)
            return [txt for _, txt in self._history]

    def record_history(self, text: str, now: float | None = None) -> None:
        cleaned = text.strip()
        if not cleaned or self.cfg.history_max_turns <= 0:
            return
        ts = time.time() if now is None else now
        with self._history_lock:
            self._history.append((ts, cleaned))
            self._prune_history_locked(ts)

    def correct(self, pass1: Pass1Decode, glossary: str = "") -> CorrectionResult:
        raw_text = pass1.text
        n_spans = len(pass1.low_conf_spans)

        if not self.cfg.enabled:
            return CorrectionResult(
                text=raw_text, raw_text=raw_text, status="disabled",
                min_prob=pass1.min_prob, n_low_conf_spans=n_spans,
            )
        if not self.cfg.api_key.strip():
            return CorrectionResult(
                text=raw_text, raw_text=raw_text, status="no_api_key",
                min_prob=pass1.min_prob, n_low_conf_spans=n_spans,
            )
        if len(strip_punct(raw_text)) < self.cfg.min_text_chars:
            self.record_history(raw_text)
            return CorrectionResult(
                text=raw_text, raw_text=raw_text, status="skipped_short",
                min_prob=pass1.min_prob, n_low_conf_spans=n_spans,
            )
        if pass1.min_prob >= self.cfg.min_prob_gate:
            self.record_history(raw_text)
            return CorrectionResult(
                text=raw_text, raw_text=raw_text, status="skipped_high_conf",
                min_prob=pass1.min_prob, n_low_conf_spans=n_spans,
            )

        history = self.get_recent_history()
        user_prompt = format_v3_user_prompt(
            raw_text,
            glossary=glossary,
            history=history,
            low_conf_spans=pass1.low_conf_spans,
        )
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": build_v3_messages(user_prompt),
            "temperature": 0,
            "max_tokens": self.cfg.max_tokens,
        }
        if self.cfg.thinking_disabled:
            payload["thinking"] = {"type": "disabled"}
        if self._extra_body:
            payload.update(self._extra_body)

        headers = {
            "Authorization": f"Bearer {self.cfg.api_key.strip()}",
            "Content-Type": "application/json",
        }
        url = f"{self.cfg.base_url.rstrip('/')}/chat/completions"

        t0 = time.perf_counter()
        try:
            resp = self.client.post(url, headers=headers, json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            body = resp.json()
            ch = (body.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            llm_raw = str(msg.get("content") or "")
            usage = body.get("usage") or {}
            ptd = usage.get("prompt_tokens_details") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            cached_tokens = int(usage.get("prompt_cache_hit_tokens") or ptd.get("cached_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
        except Exception as exc:  # noqa: BLE001
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            log.warning("cloud corrector failed (%s), falling back to pass-1 draft", type(exc).__name__)
            self.record_history(raw_text)
            return CorrectionResult(
                text=raw_text,
                raw_text=raw_text,
                status="error_fallback",
                min_prob=pass1.min_prob,
                n_low_conf_spans=n_spans,
                corrector_ms=ms,
                error=f"{type(exc).__name__}: {str(exc)[:160]}",
            )

        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        patches, is_bad = parse_patches(llm_raw)
        if is_bad:
            log.warning("cloud corrector returned malformed output (%r), falling back", llm_raw[:80])
            self.record_history(raw_text)
            return CorrectionResult(
                text=raw_text,
                raw_text=raw_text,
                status="error_fallback",
                min_prob=pass1.min_prob,
                n_low_conf_spans=n_spans,
                corrector_ms=ms,
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                completion_tokens=completion_tokens,
                error="malformed_output",
            )

        terms = extract_glossary_terms(glossary)
        out_raw, out_guard, audits = apply_patches(raw_text, patches, pass1.low_conf_spans, terms)
        if out_guard != raw_text:
            status = "corrected"
        elif out_raw != raw_text:
            status = "blocked_by_guardrail"
        else:
            status = "unchanged"

        self.record_history(out_guard)
        return CorrectionResult(
            text=out_guard,
            raw_text=raw_text,
            status=status,
            audits=audits,
            min_prob=pass1.min_prob,
            n_low_conf_spans=n_spans,
            corrector_ms=ms,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
        )

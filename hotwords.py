"""Real-time previous-reply hotword extraction and cross-talk-safe selection.

Zero-dependency pure-Python implementation designed to run inline on every
ASR request (~2-10 ms typical latency) without a background daemon.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable
from urllib.parse import unquote, urlparse

DEFAULT_WINDOW_CLASSES: tuple[str, ...] = (
    "ghostty",
    "com.mitchellh.ghostty",
    "gnome-terminal",
    "gnome-terminal-server",
    "wezterm",
    "kitty",
    "alacritty",
    "konsole",
    "xterm",
    "code",
    "cursor",
    "antigravity",
    "windsurf",
    "zed",
)

GENERIC_TITLES: frozenset[str] = frozenset({
    "",
    "~",
    "bash",
    "zsh",
    "fish",
    "sh",
    "tmux",
    "agy",
    "claude",
    "codex",
    "ghostty",
    "terminal",
    "home",
})

CHINESE_STOPWORDS: frozenset[str] = frozenset({
    "已经", "现在", "然后", "就是", "因为", "所以", "如果", "这个", "那个", "我们", "你们", "他们",
    "可以", "没有", "进行", "完成", "通过", "需要", "注意", "如下", "以下", "相关", "一下", "一些",
    "自己", "这里", "那里", "什么", "怎么", "为什么", "应该", "还是", "或者", "但是", "不过", "虽然",
    "并且", "而且", "只要", "由于", "关于", "对于", "根据", "按照", "目前", "暂时", "后续", "之前",
    "另外", "同时", "方面", "问题", "内容", "情况", "部分", "方式", "地方", "东西", "事情", "时候",
    "出来", "起来", "下去", "上去", "过来", "看到", "发现", "知道", "觉得", "确认", "检查", "验证",
    "使用", "运行", "执行", "保持", "改为", "修改", "调整", "更新", "生成", "添加", "删除", "移除",
    "直接", "所有", "全部", "每个", "不要", "不能", "不是", "不会", "一样", "一直", "比如", "原因",
    "这样", "那样", "这种", "那种", "主要", "具体", "实际", "基本", "结果", "效果", "状态", "记录",
    "文件", "路径", "目录", "代码", "命令", "说明", "总结", "建议", "开始", "结束", "继续", "处理",
    "一个", "两个", "三个", "几个", "要点", "本轮", "本次", "改动", "输出", "修改前", "修改后",
    "主要改动", "输出文件", "验证结果", "本次改动", "本次改动要点", "改动要点", "检查结果",
})

EN_STOPWORDS: frozenset[str] = frozenset({
    "file", "http", "https", "true", "false", "none", "null", "com", "org", "www",
    "the", "and", "for", "with", "from", "that", "this", "into", "pages", "page",
    "line", "lines", "csv", "txt", "md", "ok", "yes", "no", "all", "new", "old",
    "run", "set", "get",
})

# Strict particles/auxiliaries that should not start/end an extracted Chinese term.
BAD_ZH_EDGE: frozenset[str] = frozenset(
    "的了着过吗呢吧啊呀哦嘛之并且但而或及与和把被给让从向将若很太最都只就才又还已"
    "不没也这那每各某其我你他她它们谁哪怎什在是有个张号页第"
)

# Splitter only on unambiguous grammatical particles/auxiliaries so real compound morphemes
# (e.g. 正式成品, 更新提交, 元数据, 融合落地, 对比度) are never chopped apart.
_ZH_FUNC_SPLIT = re.compile(
    r"[的了着过吗呢吧啊呀哦嘛并而及或把被给让从向若很太最都只就才又还已"
    r"不没也这那每各某其我你他她它们谁哪怎什]+"
)
_LEADING_STATUS_RE = re.compile(r"^[\s✓✔✗✕✖◐◑◒◓⚠◌○●◆◈✳★•·▸▹▶▷⏳⏱]+")
_USER_HOST_SHELL_RE = re.compile(r"^[^@\s]+@[^:\s]+:\s*(?:~|/home/[^/\s]+/?)?$")
_ZH_RE = re.compile(r"[\u4e00-\u9fff]")
_MEDIA_OR_LOG_RE = re.compile(r".+\.(?:png|jpe?g|svg|pdf|log|jsonl)$", re.IGNORECASE)
_GIT_HEX_RE = re.compile(r"^[0-9a-f]{7,40}$")
_EDGE_STRIP = ".,;:!?。，；：！？、`'\"「」“”()（）[]【】—_~ "
_WIN_ID_RE = re.compile(r"(0x[0-9a-fA-F]+)")
_PBTXT_TITLE_RE = re.compile(r'title:"((?:[^"\\]|\\.)*)"')


@dataclass(frozen=True)
class ActiveWindow:
    wm_classes: tuple[str, ...]
    title: str
    clean_title: str


@dataclass(frozen=True)
class ReplyCandidate:
    source: str
    conv_id: str
    reply_text: str
    reply_ts: float
    title: str = ""
    workspaces: tuple[str, ...] = ()


@dataclass(frozen=True)
class DynamicHotwordConfig:
    enabled: bool = True
    ttl_s: float = 900.0
    max_terms: int = 20
    max_chars: int = 140
    sources: tuple[str, ...] = ("antigravity", "claude", "codex")
    window_classes: tuple[str, ...] = DEFAULT_WINDOW_CLASSES
    antigravity_dir: Path = field(default_factory=lambda: Path.home() / ".gemini/antigravity-cli")
    claude_dir: Path = field(default_factory=lambda: Path.home() / ".claude/projects")
    codex_dir: Path = field(default_factory=lambda: Path.home() / ".codex/sessions")


@dataclass
class HotwordResolution:
    terms: list[str]
    prompt: str
    source: str | None = None
    conv_id: str | None = None
    match_reason: str = "no_recent_reply"
    age_s: float | None = None
    window_class: str | None = None
    window_title: str | None = None
    resolve_ms: float = 0.0

    def to_metadata(self) -> dict:
        data = asdict(self)
        data.pop("prompt", None)
        return data


def clean_window_title(title: str) -> str:
    cleaned = _LEADING_STATUS_RE.sub("", title.strip())
    return re.sub(r"\s+", " ", cleaned).strip()


def get_active_window(timeout_s: float = 0.25) -> ActiveWindow | None:
    """Query active X11 window class and title via xprop. Fails cleanly without DISPLAY/xprop."""
    if not os.environ.get("DISPLAY"):
        return None
    try:
        root_proc = subprocess.run(
            ["xprop", "-root", "_NET_ACTIVE_WINDOW"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if root_proc.returncode != 0:
        return None
    m = _WIN_ID_RE.search(root_proc.stdout)
    if not m or m.group(1).lower() == "0x0":
        return None
    wid = m.group(1)

    try:
        win_proc = subprocess.run(
            ["xprop", "-id", wid, "WM_CLASS", "_NET_WM_NAME", "WM_NAME"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if win_proc.returncode != 0:
        return None

    wm_classes: list[str] = []
    net_title = ""
    legacy_title = ""
    for line in win_proc.stdout.splitlines():
        if line.startswith("WM_CLASS"):
            wm_classes.extend(s.lower() for s in re.findall(r'"([^"]*)"', line) if s.strip())
        elif line.startswith("_NET_WM_NAME"):
            vals = re.findall(r'"((?:[^"\\]|\\.)*)"', line)
            if vals:
                net_title = vals[0].replace('\\"', '"').replace("\\\\", "\\")
        elif line.startswith("WM_NAME"):
            vals = re.findall(r'"((?:[^"\\]|\\.)*)"', line)
            if vals:
                legacy_title = vals[0].replace('\\"', '"').replace("\\\\", "\\")

    title = net_title or legacy_title
    return ActiveWindow(
        wm_classes=tuple(dict.fromkeys(wm_classes)),
        title=title,
        clean_title=clean_window_title(title),
    )


def _parse_iso_ts(val: str | float | int | None, fallback: float) -> float:
    if val is None:
        return fallback
    if isinstance(val, (int, float)):
        v = float(val)
        return v / 1000.0 if v > 1e12 else v
    s = str(val).strip()
    if not s:
        return fallback
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return fallback


def _read_tail_lines(path: Path, max_bytes: int) -> list[str]:
    try:
        size = path.stat().st_size
    except OSError:
        return []
    if size <= 0:
        return []
    with path.open("rb") as f:
        if size > max_bytes:
            f.seek(size - max_bytes)
        raw = f.read()
    lines = raw.decode("utf-8", errors="ignore").splitlines()
    if size > max_bytes and lines:
        # Discard likely truncated leading line after mid-file seek
        lines = lines[1:]
    return lines


def _extract_from_tail(path: Path, extractor: Callable[[list[str]], object | None]) -> object | None:
    """Read expanding tail slices (64 KB -> 256 KB -> 1 MB -> 2 MB) until extractor succeeds."""
    try:
        size = path.stat().st_size
    except OSError:
        return None
    for chunk in (65536, 262144, 1048576, 2097152):
        lines = _read_tail_lines(path, chunk)
        res = extractor(lines)
        if res is not None or chunk >= size:
            return res
    return None


def _workspace_from_uri(uri: str) -> str:
    s = uri.strip()
    if s.startswith("file://"):
        return unquote(urlparse(s).path).rstrip("/")
    return s.rstrip("/")


def _workspace_tokens(ws: str) -> set[str]:
    norm = ws.strip().rstrip("/")
    if not norm:
        return set()
    tokens = {norm.lower()}
    base = Path(norm).name.lower()
    if base:
        tokens.add(base)
    return tokens


def _title_tokens(title: str) -> set[str]:
    lower = title.lower()
    toks = set(re.findall(r"[a-z0-9][a-z0-9._-]*|[\u4e00-\u9fff]+", lower))
    if lower:
        toks.add(lower)
    return toks


def _is_generic_title(clean_title: str) -> bool:
    t = clean_title.strip().lower()
    return t in GENERIC_TITLES or bool(_USER_HOST_SHELL_RE.match(t))


def _load_antigravity_meta(
    ag_dir: Path, cids: set[str], known_workspaces: set[str]
) -> dict[str, tuple[str, list[str]]]:
    meta: dict[str, tuple[str, list[str]]] = {cid: ("", []) for cid in cids}
    if not cids:
        return meta

    db_path = ag_dir / "conversation_summaries.db"
    if db_path.exists():
        con = None
        try:
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.1)
            for (ws_json,) in con.execute(
                "SELECT DISTINCT workspace_uris FROM conversation_summaries WHERE workspace_uris != '' LIMIT 200"
            ):
                try:
                    uris = json.loads(ws_json)
                except Exception:
                    continue
                if isinstance(uris, list):
                    for u in uris:
                        p = _workspace_from_uri(str(u))
                        if p:
                            base = Path(p).name.lower()
                            if base:
                                known_workspaces.add(base)
            placeholders = ",".join("?" for _ in cids)
            q = f"SELECT conversation_id, title, workspace_uris FROM conversation_summaries WHERE conversation_id IN ({placeholders})"
            for cid, title, ws_json in con.execute(q, tuple(cids)):
                ws_list: list[str] = []
                try:
                    uris = json.loads(ws_json or "[]")
                    if isinstance(uris, list):
                        ws_list = [p for u in uris if (p := _workspace_from_uri(str(u)))]
                except Exception:
                    pass
                meta[cid] = (str(title or ""), ws_list)
        except sqlite3.Error:
            pass
        finally:
            if con is not None:
                con.close()

    # Fallback / supplement from annotations/<cid>.pbtxt and history.jsonl tail
    for cid in cids:
        title, ws_list = meta[cid]
        if not title:
            pb = ag_dir / "annotations" / f"{cid}.pbtxt"
            if pb.exists():
                try:
                    m = _PBTXT_TITLE_RE.search(pb.read_text(encoding="utf-8", errors="ignore"))
                    if m:
                        title = m.group(1).replace('\\"', '"')
                except OSError:
                    pass
        meta[cid] = (title, ws_list)

    hist_path = ag_dir / "history.jsonl"
    if hist_path.exists():
        for ln in _read_tail_lines(hist_path, 32768):
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            ws = str(obj.get("workspace") or "").strip().rstrip("/")
            if ws:
                base = Path(ws).name.lower()
                if base:
                    known_workspaces.add(base)
                h_cid = obj.get("conversationId")
                if h_cid in meta:
                    t, cur_ws = meta[h_cid]
                    if ws not in cur_ws:
                        cur_ws.append(ws)
                    meta[h_cid] = (t, cur_ws)

    return meta


def _collect_antigravity_candidates(
    cfg: DynamicHotwordConfig, now: float, known_workspaces: set[str]
) -> list[ReplyCandidate]:
    brain = cfg.antigravity_dir / "brain"
    if not brain.is_dir():
        return []
    cutoff = now - cfg.ttl_s if cfg.ttl_s > 0 else 0.0
    transcripts: list[tuple[float, str, Path]] = []
    try:
        entries = list(brain.iterdir())
    except OSError:
        return []
    for sub in entries:
        tp = sub / ".system_generated/logs/transcript.jsonl"
        try:
            st = tp.stat()
        except OSError:
            continue
        if cfg.ttl_s > 0 and st.st_mtime < cutoff:
            continue
        transcripts.append((st.st_mtime, sub.name, tp))

    transcripts.sort(reverse=True)
    transcripts = transcripts[:10]
    if not transcripts:
        return []

    meta = _load_antigravity_meta(cfg.antigravity_dir, {cid for _, cid, _ in transcripts}, known_workspaces)
    candidates: list[ReplyCandidate] = []
    for mtime, cid, tp in transcripts:
        def _scan(lines: list[str]) -> list[tuple[str, float]] | None:
            replies: list[tuple[str, float]] = []
            for ln in reversed(lines):
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                if obj.get("type") != "PLANNER_RESPONSE":
                    continue
                content = (obj.get("content") or "").strip()
                if not content:
                    continue
                ts = _parse_iso_ts(obj.get("created_at"), mtime)
                replies.append((content, ts))
                # Grab a second reply only if the latest reply is tiny (< 40 chars)
                if len(replies[0][0]) >= 40 or len(replies) >= 2:
                    break
            return replies or None

        replies = _extract_from_tail(tp, _scan)
        if not replies:
            continue
        latest_text, latest_ts = replies[0]
        if cfg.ttl_s > 0 and now - latest_ts > cfg.ttl_s:
            continue
        if len(latest_text) < 40 and len(replies) >= 2:
            prev_text, prev_ts = replies[1]
            if cfg.ttl_s <= 0 or now - prev_ts <= cfg.ttl_s:
                latest_text = f"{prev_text}\n{latest_text}"

        title, ws_list = meta.get(cid, ("", []))
        for ws in ws_list:
            base = Path(ws).name.lower()
            if base:
                known_workspaces.add(base)
        candidates.append(
            ReplyCandidate(
                source="antigravity",
                conv_id=cid,
                reply_text=latest_text,
                reply_ts=latest_ts,
                title=title,
                workspaces=tuple(ws_list),
            )
        )
    return candidates


def _claude_dir_workspace_hint(proj_dir_name: str) -> str:
    # Claude encodes `/a/b/c` as `-a-b-c`; return raw dir name so tail token matching can inspect it.
    return proj_dir_name.strip("-")


def _collect_claude_candidates(
    cfg: DynamicHotwordConfig, now: float, known_workspaces: set[str]
) -> list[ReplyCandidate]:
    if not cfg.claude_dir.is_dir():
        return []
    cutoff = now - cfg.ttl_s if cfg.ttl_s > 0 else 0.0
    files: list[tuple[float, Path]] = []
    try:
        proj_dirs = [p for p in cfg.claude_dir.iterdir() if p.is_dir()]
    except OSError:
        return []

    for pd in proj_dirs:
        hint = _claude_dir_workspace_hint(pd.name).lower()
        if hint:
            known_workspaces.add(hint.split("-")[-1])
        try:
            for jp in pd.glob("*.jsonl"):
                try:
                    st = jp.stat()
                except OSError:
                    continue
                if cfg.ttl_s > 0 and st.st_mtime < cutoff:
                    continue
                files.append((st.st_mtime, jp))
        except OSError:
            continue

    files.sort(reverse=True)
    candidates: list[ReplyCandidate] = []
    for mtime, jp in files[:8]:
        def _scan(lines: list[str]) -> tuple[str, float, str] | None:
            for ln in reversed(lines):
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                if obj.get("type") != "assistant":
                    continue
                msg = obj.get("message") or {}
                content = msg.get("content")
                parts: list[str] = []
                if isinstance(content, str):
                    parts.append(content)
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            t = (block.get("text") or "").strip()
                            if t:
                                parts.append(t)
                text = "\n".join(parts).strip()
                if not text:
                    continue
                ts = _parse_iso_ts(obj.get("timestamp"), mtime)
                cwd = str(obj.get("cwd") or "").strip().rstrip("/")
                return text, ts, cwd
            return None

        res = _extract_from_tail(jp, _scan)
        if not res:
            continue
        text, ts, cwd = res  # type: ignore[misc]
        if cfg.ttl_s > 0 and now - ts > cfg.ttl_s:
            continue
        ws_list: list[str] = []
        if cwd:
            ws_list.append(cwd)
            base = Path(cwd).name.lower()
            if base:
                known_workspaces.add(base)
        else:
            ws_list.append(_claude_dir_workspace_hint(jp.parent.name))
        candidates.append(
            ReplyCandidate(
                source="claude",
                conv_id=jp.stem,
                reply_text=text,
                reply_ts=ts,
                title="",
                workspaces=tuple(ws_list),
            )
        )
    return candidates


def _iter_recent_codex_files(codex_dir: Path, cutoff: float, use_ttl: bool) -> list[tuple[float, Path]]:
    files: list[tuple[float, Path]] = []
    if not codex_dir.is_dir():
        return files

    def _add_if_recent(jp: Path) -> None:
        try:
            st = jp.stat()
        except OSError:
            return
        if use_ttl and st.st_mtime < cutoff:
            return
        files.append((st.st_mtime, jp))

    # Support flat layout (tests) and YYYY/MM/DD rollout layout without walking stale years/months.
    try:
        top_entries = sorted(codex_dir.iterdir(), key=lambda p: p.name, reverse=True)
    except OSError:
        return files
    year_dirs_seen = 0
    for e in top_entries:
        if e.is_file() and e.suffix == ".jsonl":
            _add_if_recent(e)
        elif e.is_dir():
            year_dirs_seen += 1
            if year_dirs_seen > 2:
                continue
            try:
                months = sorted([p for p in e.iterdir() if p.is_dir()], key=lambda p: p.name, reverse=True)
            except OSError:
                continue
            for jp in e.glob("*.jsonl"):
                _add_if_recent(jp)
            for m_dir in months[:2]:
                try:
                    days = sorted([p for p in m_dir.iterdir() if p.is_dir()], key=lambda p: p.name, reverse=True)
                except OSError:
                    continue
                for jp in m_dir.glob("*.jsonl"):
                    _add_if_recent(jp)
                for d_dir in days[:4]:
                    for jp in d_dir.glob("*.jsonl"):
                        _add_if_recent(jp)
    files.sort(reverse=True)
    return files


def _read_codex_cwd(path: Path) -> str:
    try:
        with path.open("rb") as f:
            head = f.read(4096).decode("utf-8", errors="ignore")
    except OSError:
        return ""
    for ln in head.splitlines():
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        if obj.get("type") == "session_meta":
            pl = obj.get("payload") or {}
            cwd = str(pl.get("cwd") or "").strip().rstrip("/")
            if cwd:
                return cwd
    return ""


def _collect_codex_candidates(
    cfg: DynamicHotwordConfig, now: float, known_workspaces: set[str]
) -> list[ReplyCandidate]:
    cutoff = now - cfg.ttl_s if cfg.ttl_s > 0 else 0.0
    files = _iter_recent_codex_files(cfg.codex_dir, cutoff, cfg.ttl_s > 0)
    candidates: list[ReplyCandidate] = []
    for mtime, jp in files[:8]:
        def _scan(lines: list[str]) -> tuple[str, float] | None:
            for ln in reversed(lines):
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                etype = obj.get("type")
                pl = obj.get("payload") or {}
                text = ""
                if etype == "response_item" and pl.get("role") == "assistant":
                    parts = [
                        (c.get("text") or "").strip()
                        for c in (pl.get("content") or [])
                        if isinstance(c, dict) and c.get("type") == "output_text"
                    ]
                    text = "\n".join(p for p in parts if p).strip()
                elif etype == "event_msg" and pl.get("type") == "agent_message":
                    text = str(pl.get("message") or "").strip()
                if text:
                    return text, _parse_iso_ts(obj.get("timestamp"), mtime)
            return None

        res = _extract_from_tail(jp, _scan)
        if not res:
            continue
        text, ts = res  # type: ignore[misc]
        if cfg.ttl_s > 0 and now - ts > cfg.ttl_s:
            continue
        cwd = _read_codex_cwd(jp)
        ws_list = (cwd,) if cwd else ()
        if cwd:
            base = Path(cwd).name.lower()
            if base:
                known_workspaces.add(base)
        candidates.append(
            ReplyCandidate(
                source="codex",
                conv_id=jp.stem,
                reply_text=text,
                reply_ts=ts,
                title="",
                workspaces=ws_list,
            )
        )
    return candidates


def clean_reply_text(raw: str) -> str:
    txt = re.sub(r"```.*?```", " ", raw, flags=re.S)
    txt = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", txt)
    txt = re.sub(r"https?://\S+|file://\S+", " ", txt)
    txt = re.sub(r"(?:/[\w.\-%]+){2,}", " ", txt)
    txt = re.sub(r"[|#>*]+", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def extract_hotwords(
    reply_text: str,
    exclude_text: str = "",
    max_terms: int = 20,
    max_chars: int = 140,
) -> list[str]:
    """Extract compact domain/technical hotwords from the latest assistant reply."""
    if not reply_text or max_terms <= 0 or max_chars <= 0:
        return []
    cleaned = clean_reply_text(reply_text)
    if not cleaned:
        return []

    seen: set[str] = {
        t.strip(_EDGE_STRIP).lower()
        for t in re.split(r"[,，、；;：:\s]+", exclude_text)
        if t.strip(_EDGE_STRIP)
    }
    selected: list[str] = []

    def add(term: str) -> bool:
        t = term.strip(_EDGE_STRIP)
        if not t or len(t) < 2 or len(t) > 22:
            return False
        has_zh = bool(_ZH_RE.search(t))
        if has_zh:
            if len(t) > 8:
                return False
            if t[0] in BAD_ZH_EDGE or t[-1] in BAD_ZH_EDGE:
                return False
        tl = t.lower()
        if tl in seen or t in CHINESE_STOPWORDS or tl in EN_STOPWORDS:
            return False
        if re.fullmatch(r"[\d.\-+%~～]+", t) or re.fullmatch(r"[A-Za-z]", t):
            return False
        if _MEDIA_OR_LOG_RE.match(tl):
            return False
        if _GIT_HEX_RE.match(tl) and any(ch.isdigit() for ch in tl):
            return False
        if has_zh and any(t in prev for prev in selected):
            return False
        cand_len = len(", ".join(selected + [t]))
        if cand_len > max_chars or len(selected) >= max_terms:
            return False
        seen.add(tl)
        selected.append(t)
        return True

    # 1. Inline code spans (keep hyphenated identifiers intact)
    for m in re.findall(r"`([^`\n]{2,30})`", reply_text):
        for part in re.split(r"[,，\s]+", m.strip()):
            if re.fullmatch(r"[A-Za-z][A-Za-z0-9._+-]{1,22}", part):
                add(part)
            elif _ZH_RE.search(part) and len(part) <= 8:
                add(part)

    # 2. Compact Markdown emphasis (**bold**, 「quote」, “quote”)
    for pat in (r"\*\*([^*\n]{2,36})\*\*", r"「([^」\n]{2,20})」", r"“([^”\n]{2,20})”"):
        for m in re.findall(pat, reply_text):
            sub = clean_reply_text(m)
            for part in re.split(r"[、,，/：:（）()「」“”·—\s]+", sub):
                part = part.strip()
                if not part:
                    continue
                if not add(part) and len(part) > 8 and _ZH_RE.search(part):
                    for frag in _ZH_FUNC_SPLIT.split(part):
                        if 2 <= len(frag) <= 7:
                            add(frag)

    # 3. English / technical identifiers in cleaned body
    for m in re.findall(r"\b[A-Za-z][A-Za-z0-9._+-]{1,22}\b", cleaned):
        add(m)

    # 4. Structured domain labels
    for m in re.findall(r"(?:方案[一二三四五12345]|第[一二三四五六七八九十\d]+[页部分阶段])", cleaned):
        add(m)

    # 5. High-frequency clean Chinese content chunks (2..6 chars)
    zh_chunks = re.findall(r"[\u4e00-\u9fff]{2,}", cleaned)
    whole_counts: Counter[str] = Counter()
    sub_counts: Counter[str] = Counter()
    for ch in zh_chunks:
        for s in _ZH_FUNC_SPLIT.split(ch):
            if len(s) < 2:
                continue
            if 2 <= len(s) <= 6 and s[0] not in BAD_ZH_EDGE and s[-1] not in BAD_ZH_EDGE:
                whole_counts[s] += 2
            for n in (4, 3, 2):
                if len(s) >= n:
                    for i in range(len(s) - n + 1):
                        sub = s[i:i + n]
                        if sub[0] not in BAD_ZH_EDGE and sub[-1] not in BAD_ZH_EDGE:
                            sub_counts[sub] += 1

    # Prefer whole content chunks first, then recurring sub-chunks not slicing existing whole terms
    ranked_whole = sorted(
        [(cnt, len(w), w) for w, cnt in whole_counts.items() if cnt >= 2 and w not in CHINESE_STOPWORDS],
        key=lambda x: (-x[0] * (1.25 if x[1] >= 3 else 1.0), -x[1], x[2]),
    )
    for _, _, w in ranked_whole:
        add(w)

    ranked_sub = sorted(
        [(cnt, len(w), w) for w, cnt in sub_counts.items() if cnt >= 2 and w not in CHINESE_STOPWORDS],
        key=lambda x: (-x[0] * (1.25 if x[1] >= 3 else 1.0), -x[1], x[2]),
    )
    for _, _, w in ranked_sub:
        add(w)

    return selected


def compose_prompt(static_ctx: str, dynamic_terms: list[str], client_prompt: str = "") -> str:
    base = static_ctx.strip()
    extra = client_prompt.strip()
    if dynamic_terms:
        dyn = f"当前上下文热词：{', '.join(dynamic_terms)}"
        combined = f"{base}；{dyn}" if base else dyn
    else:
        combined = base
    return " ".join(p for p in (combined, extra) if p)


def _match_title(cand: ReplyCandidate, clean_title_lower: str) -> bool:
    ct = cand.title.strip().lower()
    if not ct or not clean_title_lower:
        return False
    if ct == clean_title_lower:
        return True
    if len(clean_title_lower) >= 3 and clean_title_lower in ct:
        return True
    if len(ct) >= 3 and ct in clean_title_lower:
        return True
    return False


def _match_workspace(cand: ReplyCandidate, win_tokens: set[str], clean_title_lower: str) -> bool:
    for ws in cand.workspaces:
        ws_toks = _workspace_tokens(ws)
        if ws_toks & win_tokens:
            return True
        base = Path(ws.strip().rstrip("/")).name.lower()
        if base and len(base) >= 3 and clean_title_lower.endswith(f"/{base}"):
            return True
    return False


def select_candidate(
    candidates: list[ReplyCandidate],
    win: ActiveWindow | None,
    known_workspaces: set[str],
    config: DynamicHotwordConfig,
) -> tuple[ReplyCandidate | None, str]:
    if not candidates:
        return None, "no_recent_reply"

    if win is not None and config.window_classes and "*" not in config.window_classes:
        allowed = {c.lower() for c in config.window_classes}
        if not any(c.lower() in allowed for c in win.wm_classes):
            return None, "skipped_window"

    if win is None:
        return max(candidates, key=lambda c: c.reply_ts), "recent_no_x11"

    ct_low = win.clean_title.lower()
    if not _is_generic_title(win.clean_title):
        title_hits = [c for c in candidates if _match_title(c, ct_low)]
        if title_hits:
            return max(title_hits, key=lambda c: c.reply_ts), "title"

        win_toks = _title_tokens(win.clean_title)
        ws_hits = [c for c in candidates if _match_workspace(c, win_toks, ct_low)]
        if ws_hits:
            return max(ws_hits, key=lambda c: c.reply_ts), "workspace"

        # Anti-crosstalk guard: if focused window names a known workspace, don't leak another project's reply.
        if win_toks & {w.lower() for w in known_workspaces if w}:
            return None, "skipped_workspace_mismatch"

        # Also check if focused title names a workspace when candidates belong strictly to different workspaces.
        if len(ct_low) >= 2 and all(c.workspaces for c in candidates):
            return max(candidates, key=lambda c: c.reply_ts), "recent_generic"

    return max(candidates, key=lambda c: c.reply_ts), "recent_generic"


class DynamicHotwordResolver:
    """Resolve dynamic previous-reply hotwords inline per ASR request."""

    def __init__(
        self,
        config: DynamicHotwordConfig | None = None,
        window_probe: Callable[[], ActiveWindow | None] | None = None,
        time_fn: Callable[[], float] | None = None,
    ):
        self.config = config or DynamicHotwordConfig()
        self.window_probe = window_probe or get_active_window
        self.time_fn = time_fn or time.time

    def resolve(self, static_context: str = "", client_prompt: str = "") -> HotwordResolution:
        t0 = time.perf_counter()
        if not self.config.enabled:
            return HotwordResolution(
                terms=[],
                prompt=compose_prompt(static_context, [], client_prompt),
                match_reason="skipped_disabled",
                resolve_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        now = self.time_fn()
        win = self.window_probe()
        win_cls = win.wm_classes[0] if win and win.wm_classes else None
        win_title = win.title if win else None

        if win is not None and self.config.window_classes and "*" not in self.config.window_classes:
            allowed = {c.lower() for c in self.config.window_classes}
            if not any(c.lower() in allowed for c in win.wm_classes):
                return HotwordResolution(
                    terms=[],
                    prompt=compose_prompt(static_context, [], client_prompt),
                    match_reason="skipped_window",
                    window_class=win_cls,
                    window_title=win_title,
                    resolve_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

        known_workspaces: set[str] = set()
        candidates: list[ReplyCandidate] = []
        sources = {s.lower() for s in self.config.sources}
        if "antigravity" in sources:
            candidates.extend(_collect_antigravity_candidates(self.config, now, known_workspaces))
        if "claude" in sources:
            candidates.extend(_collect_claude_candidates(self.config, now, known_workspaces))
        if "codex" in sources:
            candidates.extend(_collect_codex_candidates(self.config, now, known_workspaces))

        chosen, reason = select_candidate(candidates, win, known_workspaces, self.config)
        if chosen is None:
            return HotwordResolution(
                terms=[],
                prompt=compose_prompt(static_context, [], client_prompt),
                match_reason=reason,
                window_class=win_cls,
                window_title=win_title,
                resolve_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        terms = extract_hotwords(
            chosen.reply_text,
            exclude_text=static_context,
            max_terms=self.config.max_terms,
            max_chars=self.config.max_chars,
        )
        prompt = compose_prompt(static_context, terms, client_prompt)
        return HotwordResolution(
            terms=terms,
            prompt=prompt,
            source=chosen.source,
            conv_id=chosen.conv_id,
            match_reason=reason,
            age_s=round(max(0.0, now - chosen.reply_ts), 1),
            window_class=win_cls,
            window_title=win_title,
            resolve_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

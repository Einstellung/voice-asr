"""Offline unit tests for hotwords.py and app._resolve_request_prompt."""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app as app_mod  # noqa: E402
from hotwords import (  # noqa: E402
    ActiveWindow,
    DynamicHotwordConfig,
    DynamicHotwordResolver,
    compose_prompt,
    extract_hotwords,
)


def _iso_from_ts(ts: float) -> str:
    import datetime as dt

    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).isoformat()


class ExtractHotwordsTests(unittest.TestCase):
    def test_preserves_compounds_hyphen_ids_and_filters_noise(self) -> None:
        reply = """
已完成 **正式成品** 与 **更新提交**，并在 `cc-by-nc-sa-4.0` 与 `voice-asr` 中同步了 **元数据** 与 **融合落地**。
图表从 **声学特征** 改为 **调试优化** 对比口径，详细对比见 [对比报告](file:///home/alice/projects/alpha/report.pdf)
与 `/home/alice/projects/alpha/build.sh`，附图 `fig_p9.png`、`run.log`、`records.jsonl`，提交哈希 `a1b2c3d`、`9f8e7d6c5b`。
```python
def internal_code_helper():
    return "should_be_ignored"
```
此外再次核对了 **声学特征** 与 **调试优化** 参数。
"""
        terms = extract_hotwords(
            reply,
            exclude_text="程序员技术对话 Python Git GitHub",
            max_terms=20,
            max_chars=240,
        )
        for expected in ("cc-by-nc-sa-4.0", "voice-asr", "正式成品", "更新提交", "元数据", "融合落地", "声学特征", "调试优化"):
            self.assertIn(expected, terms)
        lowered = {t.lower() for t in terms}
        for blocked in ("python", "git", "github", "fig_p9.png", "run.log", "records.jsonl", "a1b2c3d", "9f8e7d6c5b", "internal_code_helper", "should_be_ignored"):
            self.assertNotIn(blocked, lowered)

    def test_enforces_max_terms_and_max_chars(self) -> None:
        reply = " ".join(f"`termAlpha{i}`" for i in range(30))
        terms_lim = extract_hotwords(reply, max_terms=4, max_chars=200)
        self.assertLessEqual(len(terms_lim), 4)
        chars_lim = extract_hotwords(reply, max_terms=20, max_chars=35)
        self.assertLessEqual(len(", ".join(chars_lim)), 35)

    def test_compose_prompt_variants(self) -> None:
        self.assertEqual(compose_prompt("静态词表", ["声学特征", "voice-asr"], "补充提示"), "静态词表；当前上下文热词：声学特征, voice-asr 补充提示")
        self.assertEqual(compose_prompt("", ["热词A"], ""), "当前上下文热词：热词A")
        self.assertEqual(compose_prompt("静态词表", [], "补充提示"), "静态词表 补充提示")


class MultiSourceResolverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ag_dir = self.root / "antigravity"
        self.claude_dir = self.root / "claude"
        self.codex_dir = self.root / "codex"
        self.now = 1_800_000_000.0

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _cfg(self, **overrides) -> DynamicHotwordConfig:
        base = dict(
            enabled=True,
            ttl_s=900.0,
            max_terms=20,
            max_chars=140,
            sources=("antigravity", "claude", "codex"),
            antigravity_dir=self.ag_dir,
            claude_dir=self.claude_dir,
            codex_dir=self.codex_dir,
        )
        base.update(overrides)
        return DynamicHotwordConfig(**base)

    def _write_ag_db(self, rows: list[tuple[str, str, list[str]]]) -> None:
        self.ag_dir.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.ag_dir / "conversation_summaries.db")
        con.execute("CREATE TABLE IF NOT EXISTS conversation_summaries (conversation_id TEXT PRIMARY KEY, title TEXT, workspace_uris TEXT)")
        for cid, title, uris in rows:
            con.execute(
                "INSERT OR REPLACE INTO conversation_summaries VALUES (?, ?, ?)",
                (cid, title, json.dumps([f"file://{u}" for u in uris])),
            )
        con.commit()
        con.close()

    def _write_ag_transcript(self, cid: str, steps: list[dict], pad_bytes: int = 0) -> None:
        tp = self.ag_dir / "brain" / cid / ".system_generated/logs/transcript.jsonl"
        tp.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        if pad_bytes > 0:
            filler = json.dumps({"type": "USER_INPUT", "content": "x" * 1024})
            for _ in range(pad_bytes // len(filler) + 1):
                lines.append(filler)
        for st in steps:
            lines.append(json.dumps(st, ensure_ascii=False))
        tp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.utime(tp, (self.now - 5, self.now - 5))

    def test_antigravity_skips_thinking_only_merges_tiny_reply_and_handles_large_tail(self) -> None:
        self._write_ag_db([("conv-alpha-1", "音频渲染调试", ["/home/u/alpha"])])
        (self.ag_dir / "history.jsonl").write_text(
            json.dumps({"conversationId": "conv-alpha-1", "workspace": "/home/u/alpha"}) + "\n",
            encoding="utf-8",
        )
        steps = [
            {
                "type": "PLANNER_RESPONSE",
                "created_at": _iso_from_ts(self.now - 120),
                "content": "已重算 **声学特征** 与 **噪声抑制** 指标。",
            },
            {
                "type": "PLANNER_RESPONSE",
                "created_at": _iso_from_ts(self.now - 20),
                "content": "好的，已重启。",  # < 40 chars -> merges with previous within TTL
            },
            {
                "type": "PLANNER_RESPONSE",
                "created_at": _iso_from_ts(self.now - 10),
                "thinking": "only internal thought, no user-facing content",
                "content": "",
            },
        ]
        # >120 KB transcript so >64 KB single tail read triggers expansion/tail handling
        self._write_ag_transcript("conv-alpha-1", steps, pad_bytes=130_000)

        resolver = DynamicHotwordResolver(
            self._cfg(),
            window_probe=lambda: ActiveWindow(("ghostty",), "✓ alpha", "alpha"),
            time_fn=lambda: self.now,
        )
        res = resolver.resolve("Git Python")
        self.assertEqual(res.source, "antigravity")
        self.assertEqual(res.conv_id, "conv-alpha-1")
        self.assertEqual(res.match_reason, "workspace")
        self.assertIn("声学特征", res.terms)
        self.assertIn("噪声抑制", res.terms)

    def test_claude_and_codex_readers(self) -> None:
        c_file = self.claude_dir / "-home-u-MyProj" / "sess-claude.jsonl"
        c_file.parent.mkdir(parents=True, exist_ok=True)
        c_lines = [
            json.dumps({
                "type": "assistant",
                "timestamp": _iso_from_ts(self.now - 30),
                "cwd": "/home/u/MyProj",
                "message": {"content": [{"type": "text", "text": "已完成 **增量同步** 与 `cargo_vendor` 校验。"}]},
            }, ensure_ascii=False),
            json.dumps({
                "type": "assistant",
                "timestamp": _iso_from_ts(self.now - 25),
                "cwd": "/home/u/MyProj",
                "message": {"content": [{"type": "tool_use", "name": "bash"}]},
            }),
        ]
        c_file.write_text("\n".join(c_lines) + "\n", encoding="utf-8")
        os.utime(c_file, (self.now - 25, self.now - 25))

        x_file = self.codex_dir / "2026" / "12" / "08" / "rollout-codex.jsonl"
        x_file.parent.mkdir(parents=True, exist_ok=True)
        x_lines = [
            json.dumps({"type": "session_meta", "payload": {"cwd": "/home/u/CodexProj"}}),
            json.dumps({
                "type": "response_item",
                "timestamp": _iso_from_ts(self.now - 10),
                "payload": {"role": "assistant", "content": [{"type": "output_text", "text": "已启用 **异步队列** 与 `taskctl` 调度。"}]},
            }, ensure_ascii=False),
        ]
        x_file.write_text("\n".join(x_lines) + "\n", encoding="utf-8")
        os.utime(x_file, (self.now - 10, self.now - 10))

        res_c = DynamicHotwordResolver(
            self._cfg(),
            window_probe=lambda: ActiveWindow(("ghostty",), "MyProj", "MyProj"),
            time_fn=lambda: self.now,
        ).resolve()
        self.assertEqual(res_c.source, "claude")
        self.assertEqual(res_c.match_reason, "workspace")
        self.assertIn("cargo_vendor", res_c.terms)
        self.assertIn("增量同步", res_c.terms)

        res_x = DynamicHotwordResolver(
            self._cfg(),
            window_probe=lambda: ActiveWindow(("ghostty",), "CodexProj", "CodexProj"),
            time_fn=lambda: self.now,
        ).resolve()
        self.assertEqual(res_x.source, "codex")
        self.assertEqual(res_x.match_reason, "workspace")
        self.assertIn("taskctl", res_x.terms)
        self.assertIn("异步队列", res_x.terms)

    def test_window_gating_title_override_workspace_crosstalk_and_ttl(self) -> None:
        self._write_ag_db([
            ("conv-alpha", "端点调试方案", ["/home/u/alpha"]),
            ("conv-beta", "Review PRs", ["/home/u/beta-app"]),
        ])
        self._write_ag_transcript("conv-alpha", [{
            "type": "PLANNER_RESPONSE",
            "created_at": _iso_from_ts(self.now - 120),
            "content": "已更新 **端点检测** 与 `plot_metrics.py` 指标。",
        }])
        self._write_ag_transcript("conv-beta", [{
            "type": "PLANNER_RESPONSE",
            "created_at": _iso_from_ts(self.now - 10),  # newer!
            "content": "已完成 **音频面板** 与 `ReleasePkg` 打包。",
        }])

        # 1. Non-terminal window -> skipped_window
        r_firefox = DynamicHotwordResolver(
            self._cfg(),
            window_probe=lambda: ActiveWindow(("firefox_firefox",), "Docs - Mozilla Firefox", "Docs - Mozilla Firefox"),
            time_fn=lambda: self.now,
        ).resolve("固定词")
        self.assertEqual(r_firefox.match_reason, "skipped_window")
        self.assertEqual(r_firefox.terms, [])
        self.assertEqual(r_firefox.prompt, "固定词")

        # 2. Wildcard window_classes allows non-terminal windows
        r_wild = DynamicHotwordResolver(
            self._cfg(window_classes=("*",)),
            window_probe=lambda: ActiveWindow(("firefox_firefox",), "Firefox", "Firefox"),
            time_fn=lambda: self.now,
        ).resolve("固定词")
        self.assertEqual(r_wild.conv_id, "conv-beta")
        self.assertIn("ReleasePkg", r_wild.terms)

        # 3. Title match beats workspace or recency
        r_title = DynamicHotwordResolver(
            self._cfg(),
            window_probe=lambda: ActiveWindow(("ghostty",), "✓ 端点调试方案", "端点调试方案"),
            time_fn=lambda: self.now,
        ).resolve()
        self.assertEqual(r_title.conv_id, "conv-alpha")
        self.assertEqual(r_title.match_reason, "title")
        self.assertIn("plot_metrics.py", r_title.terms)

        # 4. Workspace match beats newer unrelated beta-app conversation
        r_ws = DynamicHotwordResolver(
            self._cfg(),
            window_probe=lambda: ActiveWindow(("ghostty",), "✓ alpha", "alpha"),
            time_fn=lambda: self.now,
        ).resolve()
        self.assertEqual(r_ws.conv_id, "conv-alpha")
        self.assertEqual(r_ws.match_reason, "workspace")

        # 5. Anti-crosstalk guard when window names another known workspace whose recent replies expired
        self._write_ag_db([
            ("conv-alpha-old", "Old alpha", ["/home/u/alpha"]),
            ("conv-beta-new", "Review PRs", ["/home/u/beta-app"]),
        ])
        (self.ag_dir / "brain" / "conv-alpha" / ".system_generated/logs/transcript.jsonl").unlink()
        os.utime(self.ag_dir / "brain" / "conv-beta" / ".system_generated/logs/transcript.jsonl", (self.now - 5, self.now - 5))
        r_guard = DynamicHotwordResolver(
            self._cfg(),
            window_probe=lambda: ActiveWindow(("ghostty",), "✓ alpha", "alpha"),
            time_fn=lambda: self.now,
        ).resolve("固定词")
        self.assertEqual(r_guard.match_reason, "skipped_workspace_mismatch")
        self.assertEqual(r_guard.terms, [])
        self.assertEqual(r_guard.prompt, "固定词")

        # 6. TTL expiration -> no_recent_reply
        r_ttl = DynamicHotwordResolver(
            self._cfg(ttl_s=5.0),
            window_probe=lambda: ActiveWindow(("ghostty",), "alice@host: ~", "alice@host: ~"),
            time_fn=lambda: self.now,
        ).resolve("固定词")
        self.assertEqual(r_ttl.match_reason, "no_recent_reply")
        self.assertEqual(r_ttl.terms, [])

    def test_app_resolve_request_prompt_falls_back_cleanly(self) -> None:
        orig_resolver = app_mod.dynamic_resolver
        orig_ctx = app_mod.context

        class BoomResolver:
            def resolve(self, **_kw):
                raise RuntimeError("boom")

        class StubContext:
            def get(self) -> str:
                return "静态核心词"

        try:
            app_mod.dynamic_resolver = BoomResolver()  # type: ignore[assignment]
            app_mod.context = StubContext()  # type: ignore[assignment]
            res = app_mod._resolve_request_prompt("客户端词")
            self.assertEqual(res.match_reason, "fallback_error")
            self.assertEqual(res.terms, [])
            self.assertEqual(res.prompt, "静态核心词 客户端词")
        finally:
            app_mod.dynamic_resolver = orig_resolver
            app_mod.context = orig_ctx


if __name__ == "__main__":
    unittest.main()

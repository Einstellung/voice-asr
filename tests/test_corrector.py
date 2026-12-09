"""Offline unit tests for corrector.py and app.resolve_model_revision."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import httpx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app as app_mod  # noqa: E402
from corrector import (  # noqa: E402
    CloudCorrector,
    CorrectorConfig,
    Pass1Decode,
    apply_patches,
    extract_glossary_terms,
    extract_pass1_hints,
    parse_patches,
)


class ParsePatchesTests(unittest.TestCase):
    def test_parses_no_change_arrows_think_and_malformed(self) -> None:
        self.assertEqual(parse_patches("无"), ([], False))
        self.assertEqual(parse_patches("无需修改。"), ([], False))
        self.assertEqual(
            parse_patches("<think>reasoning</think>\n1. 风案->方案\n- 见容→兼容（原为错词）"),
            ([("风案", "方案"), ("见容", "兼容")], False),
        )
        self.assertEqual(parse_patches(""), ([], True))
        self.assertEqual(parse_patches("这是一段没有按格式输出的废话"), ([], True))


class GuardrailTests(unittest.TestCase):
    def test_positive_homophone_topk_and_glossary_with_dynamic_hotwords(self) -> None:
        glossary = "通用编程词：Python, Docker；当前上下文热词：模糊度, KeyboardShell"
        terms = extract_glossary_terms(glossary)
        self.assertIn("Docker", terms)
        self.assertIn("模糊度", terms)
        self.assertIn("KeyboardShell", terms)

        draft = "请帮我把导刊儿镜像和模糊图修一下，另外检查字图。"
        spans = [
            {"start": 4, "end": 7, "chosen": "导刊儿", "p": 0.35, "alts": [{"tok": "Docker", "p": 0.25}]},
            {"start": 16, "end": 18, "chosen": "字图", "p": 0.37, "alts": [{"tok": "子图", "p": 0.28}]},
        ]
        patches = [("导刊儿", "Docker"), ("模糊图", "模糊度"), ("字图", "子图")]
        out_raw, out_guard, audits = apply_patches(draft, patches, spans, terms)
        self.assertEqual(out_raw, "请帮我把Docker镜像和模糊度修一下，另外检查子图。")
        self.assertEqual(out_guard, out_raw)
        self.assertTrue(all(a["accepted"] for a in audits))

    def test_blocks_function_words_truncation_glossary_hijack_and_non_homophone(self) -> None:
        glossary = "英文词：bug, API；中文词：反重力"
        terms = extract_glossary_terms(glossary)
        draft = "这个大版本里在测验错别字很多，还有一处完全不对。"
        spans = [
            {"start": 11, "end": 14, "chosen": "错别字", "p": 0.40, "alts": []},
        ]
        patches = [
            ("在", "再"),
            ("测验", "样"),
            ("错别字", "bug"),
            ("大版本", "反重力"),
            ("完全", "彻底"),
        ]
        _, out_guard, audits = apply_patches(draft, patches, spans, terms)
        self.assertEqual(out_guard, draft)
        reasons = [a["reason"] for a in audits]
        self.assertEqual(reasons[0], "reject_function_word")
        self.assertEqual(reasons[1], "reject_truncation")
        self.assertEqual(reasons[2], "low_phonetic_sim")
        self.assertEqual(reasons[3], "low_phonetic_sim")
        self.assertEqual(reasons[4], "low_phonetic_sim")


class CloudCorrectorTests(unittest.TestCase):
    def _mock_corrector(self, handler, **cfg_overrides) -> tuple[CloudCorrector, list[dict]]:
        calls: list[dict] = []

        def _transport(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            calls.append(body)
            return handler(request, body, len(calls))

        client = httpx.Client(transport=httpx.MockTransport(_transport))
        base_cfg = dict(
            enabled=True,
            api_key="test-key-unused",
            base_url="https://api.example.invalid/v1",
            model="deepseek-flash",
            min_prob_gate=0.75,
        )
        base_cfg.update(cfg_overrides)
        return CloudCorrector(CorrectorConfig(**base_cfg), client=client), calls

    def test_gates_and_records_history_even_when_skipped(self) -> None:
        corr_disabled = CloudCorrector(CorrectorConfig(enabled=False, api_key="k"))
        r1 = corr_disabled.correct(Pass1Decode(text="测试一下正常句子", min_prob=0.2))
        self.assertEqual(r1.status, "disabled")
        corr_disabled.close()

        corr_nokey = CloudCorrector(CorrectorConfig(enabled=True, api_key=""))
        r2 = corr_nokey.correct(Pass1Decode(text="测试一下正常句子", min_prob=0.2))
        self.assertEqual(r2.status, "no_api_key")
        corr_nokey.close()

        corr, calls = self._mock_corrector(
            lambda _req, _body, _n: httpx.Response(200, json={"choices": [{"message": {"content": "无"}}]})
        )
        r_short = corr.correct(Pass1Decode(text="好的。", min_prob=0.2))
        self.assertEqual(r_short.status, "skipped_short")
        r_hi = corr.correct(Pass1Decode(text="今天天气真不错，我们开会吧。", min_prob=0.91))
        self.assertEqual(r_hi.status, "skipped_high_conf")
        self.assertEqual(len(calls), 0)
        self.assertEqual(corr.get_recent_history(), ["好的。", "今天天气真不错，我们开会吧。"])
        corr.close()

    def test_end_to_end_payload_history_guardrail_and_metadata(self) -> None:
        def _handler(_req, _body, call_idx):
            if call_idx == 1:
                content = "字图->子图"
            else:
                content = "错别字->bug"
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": content}}],
                    "usage": {
                        "prompt_tokens": 800,
                        "prompt_cache_hit_tokens": 512,
                        "completion_tokens": 6,
                    },
                },
            )

        corr, calls = self._mock_corrector(_handler)
        spans1 = [{"start": 2, "end": 4, "chosen": "字图", "p": 0.37, "left_ctx": "这个", "right_ctx": "怎么", "alts": [{"tok": "子图", "p": 0.31}]}]
        res1 = corr.correct(Pass1Decode(text="这个字图怎么画错了", min_prob=0.37, low_conf_spans=spans1), glossary="中文词：子图")
        self.assertEqual(res1.status, "corrected")
        self.assertEqual(res1.text, "这个子图怎么画错了")
        self.assertEqual(res1.raw_text, "这个字图怎么画错了")
        self.assertEqual(calls[0]["thinking"], {"type": "disabled"})
        self.assertEqual(res1.to_metadata()["cached_tokens"], 512)
        self.assertTrue(res1.to_metadata()["changed"])

        res2 = corr.correct(Pass1Decode(text="这里面还有错别字需要检查", min_prob=0.40), glossary="英文词：bug")
        self.assertEqual(res2.status, "blocked_by_guardrail")
        self.assertEqual(res2.text, "这里面还有错别字需要检查")
        self.assertIn("这个子图怎么画错了", calls[1]["messages"][-1]["content"])
        corr.close()

    def test_fail_open_on_http_error_timeout_and_malformed(self) -> None:
        def _err_handler(_req, _body, call_idx):
            if call_idx == 1:
                raise httpx.ReadTimeout("timed out")
            if call_idx == 2:
                return httpx.Response(500, text="server error")
            return httpx.Response(200, json={"choices": [{"message": {"content": "乱七八糟未按格式"}}]})

        corr, _ = self._mock_corrector(_err_handler)
        draft = "这是一段原句文本内容"
        for expected_err in ("ReadTimeout", "RuntimeError", "malformed_output"):
            res = corr.correct(Pass1Decode(text=draft, min_prob=0.30))
            self.assertEqual(res.status, "error_fallback")
            self.assertEqual(res.text, draft)
            self.assertIn(expected_err, res.error or "")
        corr.close()


class FakeTokenizer:
    eos_token_id = 99
    pad_token_id = 98

    def __init__(self) -> None:
        self._special = {"<|im_end|>": 97, "<|endoftext|>": 99}
        self._vocab = {
            1: "language",
            2: " Chinese",
            3: "<asr_text>",
            4: "这",
            5: b"\xe5\xad",
            6: b"\x90",  # 4 + 5+6 = "子" when joined, wait: \xe5\xad\x90 is '子'
            7: b"\xe5\xad\x97",  # "字"
            8: "图",
            9: "好",
        }
        # Fix 5+6 to \xe5\xad\x90 = "子": 5 is b"\xe5\xad", 6 is b"\x90"
        self._vocab[5] = b"\xe5\xad"
        self._vocab[6] = b"\x90"
        # Wait: let's add 10 for "字" and 7 for b"\xe5\xad\x97"? No, 7 is already b"\xe5\xad\x97" ("字")!

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "<asr_text>":
            return [3]
        return []

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        buf = bytearray()
        out = []
        for tid in ids:
            val = self._vocab.get(tid, "")
            if isinstance(val, bytes):
                buf.extend(val)
            else:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                out.append(val)
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)


class FakeProcessor:
    def __init__(self) -> None:
        self.tokenizer = FakeTokenizer()

    def decode(self, gen, return_format: str = "transcription_only") -> list[str]:
        ids = [int(x) for x in gen[0].tolist()]
        raw = self.tokenizer.decode(ids)
        if "<asr_text>" in raw:
            raw = raw.split("<asr_text>", 1)[1]
        return [raw]


class Pass1ExtractAndAppTests(unittest.TestCase):
    def test_extract_pass1_hints_utf8_grouping_and_spans(self) -> None:
        proc = FakeProcessor()
        # prompt_len=2, generated tokens: [1, 2, 3(<asr_text>), 4('这'), 5(\xe5\xad), 6(\x90 -> '子'), 8('图'), 9('好'), 99(eos)]
        gen_ids = [1, 2, 3, 4, 5, 6, 8, 9, 99]
        sequences = torch.tensor([[10, 11] + gen_ids], dtype=torch.long)

        vocab_size = 100
        scores = []
        for idx, tid in enumerate(gen_ids):
            logits = torch.full((1, vocab_size), -10.0)
            if tid == 5:
                logits[0, 5] = 0.0
                logits[0, 7] = -0.3  # alternative '字' on partial prefix -> 5+7? No, 5 is first byte, replace 5 with 7 wouldn't match suffix 6, so put low prob on tid=6 step instead!
            elif tid == 6:
                logits[0, 6] = 0.2
                logits[0, 12] = -10.0
            else:
                logits[0, tid] = 4.0
            scores.append(logits)

        # Make step for tid=8 ('图') low confidence with alt '徒' if needed, or test tid=4 ('这') high and tid=8 low:
        scores[6][0, 8] = 0.0
        scores[6][0, 9] = -0.4  # alt '好' ~0.35

        # Also check multi-byte UTF-8 grouping: step 3 (tid=4) high, steps 4+5 (tid=5,6 -> '子') grouped cleanly without \ufffd
        res = extract_pass1_hints(sequences, scores, prompt_len=2, processor=proc, conf_thresh=0.85)
        self.assertEqual(res.text, "这子图好")
        self.assertLess(res.min_prob, 0.70)
        chosen_spans = [sp["chosen"] for sp in res.low_conf_spans]
        self.assertIn("图", chosen_spans)
        fig_span = next(sp for sp in res.low_conf_spans if sp["chosen"] == "图")
        self.assertEqual(fig_span["left_ctx"], "这子")
        self.assertEqual(fig_span["right_ctx"], "好")
        self.assertTrue(any(a["tok"] == "好" for a in fig_span["alts"]))

    def test_resolve_model_revision(self) -> None:
        self.assertEqual(
            app_mod.resolve_model_revision(app_mod.DEFAULT_MODEL_ID, None),
            app_mod.DEFAULT_MODEL_REVISION,
        )
        self.assertEqual(app_mod.resolve_model_revision("xinyuan-h/Qwen3-ASR-1.7B-Whisper", None), "")
        self.assertEqual(app_mod.resolve_model_revision("Qwen/Qwen3-ASR-0.6B-hf", None), "")
        self.assertEqual(
            app_mod.resolve_model_revision("xinyuan-h/Qwen3-ASR-1.7B-Whisper", " abc123 "),
            "abc123",
        )


if __name__ == "__main__":
    unittest.main()

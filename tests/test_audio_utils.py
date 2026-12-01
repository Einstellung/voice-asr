"""Offline unit tests for audio_utils.py."""
from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audio_utils import TARGET_SR, decode_to_16k_mono, normalize_level, speech_activity, voiced_stats


class AudioUtilsTests(unittest.TestCase):
    def test_decode_resamples_stereo_48k_to_mono_16k(self) -> None:
        t = np.arange(48000, dtype=np.float32) / 48000.0
        mono = 0.2 * np.sin(2 * np.pi * 440.0 * t)
        stereo = np.stack([mono, mono], axis=1)
        buf = io.BytesIO()
        sf.write(buf, stereo, 48000, format="WAV", subtype="PCM_16")
        decoded = decode_to_16k_mono(buf.getvalue())
        self.assertEqual(decoded.dtype, np.float32)
        self.assertAlmostEqual(decoded.size, TARGET_SR, delta=16)

    def test_voiced_stats_and_normalize_quiet_signal(self) -> None:
        t = np.arange(TARGET_SR, dtype=np.float32) / TARGET_SR
        quiet = (0.01 * np.sin(2 * np.pi * 300.0 * t)).astype(np.float32)
        rms_before, count = voiced_stats(quiet, floor_dbfs=-50.0)
        self.assertGreater(count, TARGET_SR // 2)
        self.assertLess(rms_before, -35.0)
        norm, _, gain_db = normalize_level(quiet, target_dbfs=-20.0, floor_dbfs=-50.0)
        self.assertGreater(gain_db, 10.0)
        rms_after, _ = voiced_stats(norm, floor_dbfs=-50.0)
        self.assertGreater(rms_after, rms_before)
        self.assertAlmostEqual(rms_after, -20.0, delta=1.5)

    def test_silence_returns_zero_count(self) -> None:
        silence = np.zeros(TARGET_SR, dtype=np.float32)
        rms_db, count = voiced_stats(silence, floor_dbfs=-50.0)
        self.assertEqual(count, 0)
        self.assertEqual(rms_db, -200.0)

    def test_speech_activity_rejects_steady_room_hiss(self) -> None:
        rng = np.random.default_rng(42)
        # Steady -46 dBFS room noise across 2 seconds
        hiss = (0.005 * rng.standard_normal(TARGET_SR * 2)).astype(np.float32)
        active_s, max_run_s = speech_activity(hiss, floor_dbfs=-50.0)
        self.assertEqual(max_run_s, 0.0)
        self.assertLess(active_s, 0.1)

    def test_speech_activity_rejects_isolated_click_spike(self) -> None:
        audio = np.zeros(TARGET_SR * 2, dtype=np.float32)
        # Single 20ms click spike in silence
        audio[8000:8320] = 0.25
        active_s, max_run_s = speech_activity(audio, floor_dbfs=-50.0)
        self.assertLess(max_run_s, 0.08)
        self.assertLess(active_s, 0.08)

    def test_speech_activity_preserves_quiet_whisper(self) -> None:
        rng = np.random.default_rng(7)
        audio = (0.0003 * rng.standard_normal(TARGET_SR * 2)).astype(np.float32)  # ~ -70 dBFS floor
        t = np.arange(int(TARGET_SR * 0.6), dtype=np.float32) / TARGET_SR
        # 0.6s quiet whisper at ~ -45 dBFS peak/rms
        whisper = (0.008 * np.sin(2 * np.pi * 260.0 * t)).astype(np.float32)
        audio[TARGET_SR // 2 : TARGET_SR // 2 + whisper.size] += whisper
        active_s, max_run_s = speech_activity(audio, floor_dbfs=-50.0)
        self.assertGreaterEqual(active_s, 0.5)
        self.assertGreaterEqual(max_run_s, 0.5)


if __name__ == "__main__":
    unittest.main()

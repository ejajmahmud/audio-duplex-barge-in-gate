import contextlib
import io
import json
import math
import os
import struct
import tempfile
import unittest
from audio_duplex_barge_in_gate import (
    DuplexBargeInGate,
    DuplexGateError,
    DuplexState,
    GateConfig,
    GateEvent,
)
from audio_duplex_barge_in_gate.cli import main


def _sine(amp: float, freq: float, n: int = 320, sr: int = 16000):
    return [amp * math.sin(2.0 * math.pi * freq * i / sr) for i in range(n)]


class TestAudioDuplexBargeInGate(unittest.TestCase):
    def test_echo_suppression_prevents_false_barge_in_during_tts(self):
        gate = DuplexBargeInGate(GateConfig(speech_confirm_frames=3, echo_suppression_ratio=1.6))
        gate.set_agent_speaking(True)
        tts = _sine(0.20, 320.0)
        mic_echo = _sine(0.22, 320.0)  # ratio 1.1 < 1.6 -> acoustic echo!
        for _ in range(6):
            res = gate.process_frame(mic_echo, tts_ref_samples=tts)
            self.assertFalse(res.cancel_tts)
            self.assertEqual(res.event, GateEvent.ECHO_SUPPRESSED)
        self.assertEqual(gate.state, DuplexState.AGENT_SPEAKING)

    def test_double_talk_triggers_instant_cancel_tts(self):
        gate = DuplexBargeInGate(GateConfig(speech_confirm_frames=3, echo_suppression_ratio=1.6))
        gate.set_agent_speaking(True)
        tts = _sine(0.12, 280.0)
        user = _sine(0.65, 500.0)
        events = [gate.process_frame(user, tts_ref_samples=tts) for _ in range(3)]
        self.assertEqual(events[-1].event, GateEvent.BARGE_IN_CANCEL_TTS)
        self.assertTrue(events[-1].cancel_tts)
        self.assertFalse(gate.agent_speaking)

    def test_hangover_holds_turn_and_emits_speech_end(self):
        gate = DuplexBargeInGate(GateConfig(speech_confirm_frames=2, hangover_frames=3))
        voice = _sine(0.4, 420.0)
        silence = _sine(0.0005, 100.0)
        gate.process_frame(voice)
        r2 = gate.process_frame(voice)
        self.assertEqual(r2.event, GateEvent.USER_SPEECH_START)
        # 2 frames of silence still held in hangover
        self.assertEqual(gate.process_frame(silence).state, DuplexState.USER_SPEAKING)
        self.assertEqual(gate.process_frame(silence).state, DuplexState.USER_SPEAKING)
        # 3rd frame expires hangover
        r_end = gate.process_frame(silence)
        self.assertEqual(r_end.event, GateEvent.USER_SPEECH_END)
        self.assertEqual(r_end.state, DuplexState.IDLE)

    def test_post_tts_cooldown_transitions_to_idle(self):
        gate = DuplexBargeInGate(GateConfig(post_tts_cooldown_frames=2))
        gate.set_agent_speaking(True)
        gate.set_agent_speaking(False)
        self.assertEqual(gate.state, DuplexState.COOLDOWN)
        silence = _sine(0.0005, 100.0)
        r1 = gate.process_frame(silence)
        self.assertEqual(r1.state, DuplexState.COOLDOWN)
        r2 = gate.process_frame(silence)
        self.assertEqual(r2.state, DuplexState.IDLE)
        self.assertEqual(r2.event, GateEvent.COOLDOWN_COMPLETE)

    def test_pcm16_decoding_and_zcr_rejection_of_dc_hum(self):
        gate = DuplexBargeInGate(GateConfig(zcr_min=0.02, zcr_max=0.45))
        # High-amplitude DC signal has ZCR=0, rejected as non-speech
        dc_pcm = struct.pack("<320h", *([12000] * 320))
        for _ in range(4):
            res = gate.process_pcm16(dc_pcm)
            self.assertFalse(res.is_speech_candidate)

    def test_validation_errors(self):
        with self.assertRaises(DuplexGateError):
            GateConfig(echo_suppression_ratio=0.9)
        gate = DuplexBargeInGate()
        with self.assertRaises(DuplexGateError):
            gate.process_frame([])
        with self.assertRaises(DuplexGateError):
            gate.process_pcm16(b"\x00\x01\x02")

    def test_cli_demo_and_file_mode(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(main([]), 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["summary"]["bargeInCount"], 1)
        self.assertGreaterEqual(out["summary"]["echoSuppressedFrames"], 4)

        payload = {"frames": [{"mic": _sine(0.5, 450.0), "tts_ref": None, "agent_speaking": False}] * 3}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump(payload, fh)
            path = fh.name
        try:
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                self.assertEqual(main(["--input", path]), 0)
            self.assertEqual(json.loads(buf2.getvalue())["summary"]["speechTurns"], 1)
        finally:
            os.remove(path)

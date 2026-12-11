"""CLI for Audio Duplex Barge-In Gate."""
import argparse
import json
import math
from typing import List, Optional
from .core import DuplexBargeInGate, GateConfig


def _tone(amp: float, freq_hz: float, n: int = 320, sr: int = 16000) -> List[float]:
    return [amp * math.sin(2.0 * math.pi * freq_hz * i / sr) for i in range(n)]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run full-duplex voice barge-in detection")
    parser.add_argument("--input", help="JSON file with frame amplitudes/samples or precomputed stream")
    parser.add_argument("--echo-ratio", type=float, default=1.6, help="Double-talk echo suppression ratio")
    args = parser.parse_args(argv)

    gate = DuplexBargeInGate(GateConfig(echo_suppression_ratio=args.echo_ratio))
    if args.input:
        with open(args.input, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        stream = [
            (f["mic"], f.get("tts_ref"), f.get("agent_speaking"))
            for f in payload["frames"]
        ]
    else:
        silence = _tone(0.001, 100.0)
        tts_only = _tone(0.12, 280.0)
        user_barge = _tone(0.60, 520.0)
        stream = (
            [(silence, None, False)] * 3
            + [(tts_only, tts_only, True)] * 4
            + [(user_barge, tts_only, None)] * 4
            + [(silence, None, None)] * 12
        )

    analyses, summary = gate.process_stream(stream)
    events = [
        {"frame": a.frame_index, "event": a.event.value, "state": a.state.value, "cancelTts": a.cancel_tts}
        for a in analyses
        if a.event.value != "none"
    ]
    print(json.dumps({
        "summary": {
            "totalFrames": summary.total_frames,
            "speechFrames": summary.speech_frames,
            "bargeInCount": summary.barge_in_count,
            "echoSuppressedFrames": summary.echo_suppressed_frames,
            "speechTurns": summary.speech_turns,
        },
        "events": events,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

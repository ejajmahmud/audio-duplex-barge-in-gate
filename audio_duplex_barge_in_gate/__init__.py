"""Audio Duplex Barge-In Gate: full-duplex VAD, echo suppression, and cancel-TTS detector."""
from .core import (
    DuplexBargeInGate,
    DuplexGateError,
    DuplexState,
    FrameAnalysis,
    GateConfig,
    GateEvent,
    StreamSummary,
)

__version__ = "0.1.0"
__all__ = [
    "DuplexBargeInGate",
    "DuplexGateError",
    "DuplexState",
    "FrameAnalysis",
    "GateConfig",
    "GateEvent",
    "StreamSummary",
]

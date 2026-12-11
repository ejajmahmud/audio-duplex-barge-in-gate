"""Full-duplex voice turn gate with RMS/ZCR VAD, echo suppression, and barge-in cancellation."""
import math
import struct
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Sequence, Tuple


class DuplexGateError(ValueError):
    """Raised on invalid audio frame format or gate configuration."""


class DuplexState(str, Enum):
    IDLE = "idle"
    AGENT_SPEAKING = "agent_speaking"
    USER_SPEAKING = "user_speaking"
    BARGE_IN_ACTIVE = "barge_in_active"
    COOLDOWN = "cooldown"


class GateEvent(str, Enum):
    NONE = "none"
    USER_SPEECH_START = "user_speech_start"
    BARGE_IN_CANCEL_TTS = "barge_in_cancel_tts"
    USER_SPEECH_END = "user_speech_end"
    ECHO_SUPPRESSED = "echo_suppressed"
    COOLDOWN_COMPLETE = "cooldown_complete"


@dataclass(frozen=True)
class GateConfig:
    """Acoustic and state-machine thresholds for full-duplex barge-in detection."""
    sample_rate_hz: int = 16000
    frame_ms: int = 20
    snr_speech_db: float = 9.0
    min_speech_dbfs: float = -42.0
    zcr_min: float = 0.015
    zcr_max: float = 0.45
    speech_confirm_frames: int = 3
    hangover_frames: int = 10
    echo_suppression_ratio: float = 1.6
    post_tts_cooldown_frames: int = 4
    initial_noise_dbfs: float = -58.0
    noise_ewma_alpha: float = 0.08

    def __post_init__(self) -> None:
        if self.sample_rate_hz <= 0 or self.frame_ms <= 0:
            raise DuplexGateError("sample_rate_hz and frame_ms must be positive")
        if self.speech_confirm_frames <= 0 or self.hangover_frames < 0:
            raise DuplexGateError("Invalid speech_confirm_frames or hangover_frames")
        if not (0.0 <= self.zcr_min < self.zcr_max <= 1.0):
            raise DuplexGateError("Invalid ZCR bounds")
        if self.echo_suppression_ratio <= 1.0:
            raise DuplexGateError("echo_suppression_ratio must exceed 1.0")
        if not (0.0 < self.noise_ewma_alpha <= 1.0):
            raise DuplexGateError("noise_ewma_alpha must be in (0, 1]")


@dataclass(frozen=True)
class FrameAnalysis:
    """Per-frame acoustic metrics and gate transition output."""
    frame_index: int
    rms_dbfs: float
    noise_floor_dbfs: float
    snr_db: float
    zcr: float
    echo_ratio: float
    is_speech_candidate: bool
    state: DuplexState
    event: GateEvent
    cancel_tts: bool


@dataclass(frozen=True)
class StreamSummary:
    """Aggregate statistics over a processed sequence of audio frames."""
    total_frames: int
    speech_frames: int
    barge_in_count: int
    echo_suppressed_frames: int
    speech_turns: int
    final_noise_floor_dbfs: float


def _rms(samples: Sequence[float]) -> float:
    if not samples:
        return 0.0
    sq = sum(s * s for s in samples) / len(samples)
    return math.sqrt(sq)


def _rms_to_dbfs(rms_val: float) -> float:
    return 20.0 * math.log10(max(1e-7, rms_val))


def _zero_crossing_rate(samples: Sequence[float]) -> float:
    if len(samples) < 2:
        return 0.0
    crossings = 0
    prev = samples[0]
    for cur in samples[1:]:
        if (prev >= 0.0 and cur < 0.0) or (prev < 0.0 and cur >= 0.0):
            crossings += 1
        prev = cur
    return crossings / (len(samples) - 1)


def _decode_pcm16(pcm_bytes: bytes) -> List[float]:
    if len(pcm_bytes) % 2 != 0:
        raise DuplexGateError("PCM-16 byte buffer length must be even")
    if not pcm_bytes:
        return []
    count = len(pcm_bytes) // 2
    ints = struct.unpack(f"<{count}h", pcm_bytes)
    return [v / 32768.0 for v in ints]


class DuplexBargeInGate:
    """Stateful full-duplex voice activity and barge-in detector."""

    def __init__(self, config: Optional[GateConfig] = None) -> None:
        self.config = config or GateConfig()
        self._state = DuplexState.IDLE
        self._agent_speaking = False
        self._noise_floor_dbfs = self.config.initial_noise_dbfs
        self._confirm_streak = 0
        self._hangover_rem = 0
        self._cooldown_rem = 0
        self._frame_index = 0

        self._speech_frames = 0
        self._barge_in_count = 0
        self._echo_suppressed = 0
        self._speech_turns = 0

    @property
    def state(self) -> DuplexState:
        return self._state

    @property
    def agent_speaking(self) -> bool:
        return self._agent_speaking

    @property
    def noise_floor_dbfs(self) -> float:
        return self._noise_floor_dbfs

    def set_agent_speaking(self, active: bool) -> None:
        """Notifies the gate when TTS playback begins or finishes."""
        if active and not self._agent_speaking:
            self._agent_speaking = True
            self._confirm_streak = 0
            if self._state in (DuplexState.IDLE, DuplexState.COOLDOWN):
                self._state = DuplexState.AGENT_SPEAKING
        elif not active and self._agent_speaking:
            self._agent_speaking = False
            self._confirm_streak = 0
            if self._state == DuplexState.AGENT_SPEAKING:
                if self.config.post_tts_cooldown_frames > 0:
                    self._state = DuplexState.COOLDOWN
                    self._cooldown_rem = self.config.post_tts_cooldown_frames
                else:
                    self._state = DuplexState.IDLE

    def process_pcm16(
        self,
        pcm_bytes: bytes,
        tts_ref_pcm_bytes: Optional[bytes] = None,
    ) -> FrameAnalysis:
        """Decodes little-endian signed PCM-16 bytes and processes the frame."""
        mic = _decode_pcm16(pcm_bytes)
        ref = _decode_pcm16(tts_ref_pcm_bytes) if tts_ref_pcm_bytes is not None else None
        return self.process_frame(mic, tts_ref_samples=ref)

    def process_frame(
        self,
        mic_samples: Sequence[float],
        tts_ref_samples: Optional[Sequence[float]] = None,
    ) -> FrameAnalysis:
        """Evaluates one normalized [-1.0, 1.0] mic frame and returns turn/barge-in decisions."""
        if not mic_samples:
            raise DuplexGateError("mic_samples cannot be empty")

        mic_rms = _rms(mic_samples)
        rms_dbfs = _rms_to_dbfs(mic_rms)
        zcr = _zero_crossing_rate(mic_samples)
        snr_db = rms_dbfs - self._noise_floor_dbfs

        ref_rms = _rms(tts_ref_samples) if tts_ref_samples else 0.0
        echo_ratio = (mic_rms / ref_rms) if ref_rms > 1e-6 else float("inf")

        acoustic_speech = (
            rms_dbfs >= self.config.min_speech_dbfs
            and snr_db >= self.config.snr_speech_db
            and (self.config.zcr_min <= zcr <= self.config.zcr_max)
        )

        event = GateEvent.NONE
        cancel_tts = False
        echo_blocked = False

        if self._agent_speaking and ref_rms > 1e-6 and acoustic_speech:
            if echo_ratio < self.config.echo_suppression_ratio:
                echo_blocked = True
                acoustic_speech = False
                self._echo_suppressed += 1
                event = GateEvent.ECHO_SUPPRESSED

        # Update adaptive noise floor only on clean non-speech, non-echo frames
        if not acoustic_speech and not echo_blocked and not self._agent_speaking:
            a = self.config.noise_ewma_alpha
            self._noise_floor_dbfs = min(-25.0, (1.0 - a) * self._noise_floor_dbfs + a * rms_dbfs)

        # State transitions
        if self._state == DuplexState.COOLDOWN:
            self._cooldown_rem -= 1
            if acoustic_speech:
                self._confirm_streak += 1
                if self._confirm_streak >= self.config.speech_confirm_frames:
                    self._state = DuplexState.USER_SPEAKING
                    self._hangover_rem = self.config.hangover_frames
                    self._speech_turns += 1
                    event = GateEvent.USER_SPEECH_START
            else:
                self._confirm_streak = 0
                if self._cooldown_rem <= 0:
                    self._state = DuplexState.IDLE
                    event = GateEvent.COOLDOWN_COMPLETE

        elif self._state == DuplexState.IDLE:
            if acoustic_speech:
                self._confirm_streak += 1
                if self._confirm_streak >= self.config.speech_confirm_frames:
                    self._state = DuplexState.USER_SPEAKING
                    self._hangover_rem = self.config.hangover_frames
                    self._speech_turns += 1
                    event = GateEvent.USER_SPEECH_START
            else:
                self._confirm_streak = 0

        elif self._state == DuplexState.AGENT_SPEAKING:
            if acoustic_speech:
                self._confirm_streak += 1
                if self._confirm_streak >= self.config.speech_confirm_frames:
                    self._state = DuplexState.BARGE_IN_ACTIVE
                    self._agent_speaking = False
                    self._hangover_rem = self.config.hangover_frames
                    self._barge_in_count += 1
                    self._speech_turns += 1
                    cancel_tts = True
                    event = GateEvent.BARGE_IN_CANCEL_TTS
            else:
                self._confirm_streak = 0

        elif self._state == DuplexState.BARGE_IN_ACTIVE:
            # Transition smoothly into active user speaking once TTS cancel has fired
            if acoustic_speech:
                self._state = DuplexState.USER_SPEAKING
                self._hangover_rem = self.config.hangover_frames
            else:
                self._hangover_rem -= 1
                if self._hangover_rem <= 0:
                    self._state = DuplexState.IDLE
                    self._confirm_streak = 0
                    event = GateEvent.USER_SPEECH_END

        elif self._state == DuplexState.USER_SPEAKING:
            if acoustic_speech:
                self._hangover_rem = self.config.hangover_frames
            else:
                self._hangover_rem -= 1
                if self._hangover_rem <= 0:
                    self._state = DuplexState.IDLE
                    self._confirm_streak = 0
                    event = GateEvent.USER_SPEECH_END

        if self._state in (DuplexState.USER_SPEAKING, DuplexState.BARGE_IN_ACTIVE):
            self._speech_frames += 1

        res = FrameAnalysis(
            frame_index=self._frame_index,
            rms_dbfs=round(rms_dbfs, 3),
            noise_floor_dbfs=round(self._noise_floor_dbfs, 3),
            snr_db=round(snr_db, 3),
            zcr=round(zcr, 4),
            echo_ratio=round(echo_ratio, 3) if math.isfinite(echo_ratio) else 999.0,
            is_speech_candidate=acoustic_speech,
            state=self._state,
            event=event,
            cancel_tts=cancel_tts,
        )
        self._frame_index += 1
        return res

    def process_stream(
        self,
        frames: Sequence[Tuple[Sequence[float], Optional[Sequence[float]], Optional[bool]]],
    ) -> Tuple[List[FrameAnalysis], StreamSummary]:
        """Processes a stream of `(mic_samples, tts_ref_samples, agent_speaking_flag)` tuples."""
        results: List[FrameAnalysis] = []
        for mic, ref, agent_flag in frames:
            if agent_flag is not None:
                self.set_agent_speaking(agent_flag)
            results.append(self.process_frame(mic, tts_ref_samples=ref))
        summary = StreamSummary(
            total_frames=len(results),
            speech_frames=self._speech_frames,
            barge_in_count=self._barge_in_count,
            echo_suppressed_frames=self._echo_suppressed,
            speech_turns=self._speech_turns,
            final_noise_floor_dbfs=round(self._noise_floor_dbfs, 3),
        )
        return results, summary

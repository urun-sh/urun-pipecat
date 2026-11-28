#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the voice-agent mic example's caption lane.

The caption lane runs beside the voice session, so these tests pin the
contract the UI wiring depends on: the module imports and builds with no
STT work, interim events carry the turn's running partial (not raw
fragments) and the final closes the turn exactly once, every VAD
boundary is its own committed turn, a slow or hung transcription
endpoint can never block ``feed`` or ``stop``, the audio stuck between
the lane and the transcription service stays bounded while the endpoint
stalls and drains once it catches up, and caption-lane failure
surfaces through the error callback without taking the lane down
ungracefully. Everything runs against a local fake of the transcription
wire and a deterministic VAD — no hardware, no network beyond loopback,
no production dials.
"""

import asyncio
import importlib.util
import struct
import sys
import time
from pathlib import Path

import pytest
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams

from test_stt_service import FakeUrunRealtimeServer
from urun_pipecat import DEFAULT_URUN_STT_MODEL

EXAMPLE_DIR = Path(__file__).resolve().parent.parent / "examples" / "voice-agent-mic"

TEST_KEY = "urun_sk_caption_test"
BLOCK_SAMPLES = 960
"""The mic picker's chunk: 40 ms of mono PCM16 at 24 kHz."""
CHUNK_SECONDS = BLOCK_SAMPLES / 24000
SPEAK_AMPLITUDE = 8000


@pytest.fixture
def captions():
    """The example's caption module, loaded like the mic example's."""
    spec = importlib.util.spec_from_file_location("captions", EXAMPLE_DIR / "captions.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["captions"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
async def stt_server():
    """uRun's realtime transcription session, as a local WebSocket server."""
    server = await FakeUrunRealtimeServer(model=DEFAULT_URUN_STT_MODEL, api_key=TEST_KEY).start()
    yield server
    await server.close()


class ThresholdVAD(VADAnalyzer):
    """A deterministic VAD: a chunk whose peak crosses the threshold is
    speech. No model is involved, so turn boundaries land at fixed times
    in the synthetic feed."""

    def __init__(self, *, threshold: int = 1000, **kwargs):
        # The peak threshold alone decides speech, so the analyzer's
        # volume gate is switched off — an alternating tone's RMS is far
        # below the default min_volume even at full amplitude.
        kwargs.setdefault("params", VADParams(min_volume=0.0))
        super().__init__(**kwargs)
        self.threshold = threshold

    def num_frames_required(self) -> int:
        # One 32 ms window of mono PCM16 at the caption lane's 16 kHz.
        return 512

    def voice_confidence(self, buffer: bytes) -> float:
        count = len(buffer) // 2
        if count == 0:
            return 0.0
        samples = struct.unpack_from(f"<{count}h", buffer)
        return 1.0 if max(abs(s) for s in samples) >= self.threshold else 0.0


def _speak_chunk() -> bytes:
    return struct.pack(
        f"<{BLOCK_SAMPLES}h", *[SPEAK_AMPLITUDE * (i % 2) for i in range(BLOCK_SAMPLES)]
    )


def _silence_chunk() -> bytes:
    return bytes(BLOCK_SAMPLES * 2)


async def _feed_turn(captions_lane, *, speak: int = 10, silence: int = 10):
    """One paced utterance: speech, then the silence that closes it.

    VAD boundaries are wall-clock durations, so the feed is paced like
    real capture instead of bursted.
    """
    for _ in range(speak):
        captions_lane.feed(_speak_chunk())
        await asyncio.sleep(CHUNK_SECONDS)
    for _ in range(silence):
        captions_lane.feed(_silence_chunk())
        await asyncio.sleep(CHUNK_SECONDS)


async def _wait_until(predicate, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("timed out waiting for the caption lane")


def _build(captions, server, events, errors, **kwargs):
    return captions.build_captions(
        api_key=TEST_KEY,
        base_url=server.url,
        on_event=lambda text, final: events.append((text, final)),
        on_error=errors.append,
        vad_analyzer=ThresholdVAD(),
        **kwargs,
    )


class TestBuild:
    async def test_missing_key_fails_loudly_at_build(self, captions, monkeypatch):
        monkeypatch.delenv("URUN_API_KEY", raising=False)
        with pytest.raises(ValueError, match="URUN_API_KEY"):
            captions.build_captions(on_event=lambda text, final: None)

    def test_import_does_no_stt_work(self, captions):
        # Importing the module loads none of the VAD audio stack and no
        # service: wiring that never builds captions does zero STT work.
        source = (EXAMPLE_DIR / "captions.py").read_text()
        for marker in ("from urun_pipecat", "from pipecat.audio.vad"):
            top_level = [line for line in source.splitlines() if line.startswith(marker)]
            assert top_level == []

    async def test_events_and_errors_never_raise(self, captions, stt_server):
        # A UI callback that raises is a UI bug: the lane keeps running
        # and reports it through the error callback.
        events = []
        errors = []

        def raising_event(text, final):
            raise RuntimeError("ui bug")

        lane = captions.build_captions(
            api_key=TEST_KEY,
            base_url=stt_server.url,
            on_event=raising_event,
            on_error=errors.append,
            vad_analyzer=ThresholdVAD(),
        )
        try:
            await lane.start()
            await _feed_turn(lane)
            await _wait_until(lambda: any("event callback raised" in e for e in errors))
        finally:
            await lane.stop()
        assert events == []  # The raising callback never recorded anything.


class TestCaptionFlow:
    async def test_interims_carry_the_running_partial_and_final_closes_the_turn(
        self, captions, stt_server
    ):
        events: list[tuple[str, bool]] = []
        errors: list[str] = []
        lane = _build(captions, stt_server, events, errors)
        try:
            await lane.start()
            await _feed_turn(lane)
            await _wait_until(lambda: any(final for _, final in events))
        finally:
            await lane.stop()

        interim = [text for text, final in events if not final]
        final = [text for text, final in events if final]
        # Interims are the full text so far — "Hello", then "Hello there"
        # — replaceable in place, not the raw deltas ("Hello", " there").
        assert interim == ["Hello", "Hello there"]
        assert final == ["Hello there"]
        assert errors == []

    async def test_every_boundary_is_its_own_turn(self, captions, stt_server):
        stt_server.utterances = [
            (["Hi"], "Hi"),
            (["How", " are you"], "How are you"),
        ]
        events: list[tuple[str, bool]] = []
        errors: list[str] = []
        lane = _build(captions, stt_server, events, errors)
        try:
            await lane.start()
            await _feed_turn(lane)
            await _wait_until(lambda: events.count(("Hi", True)) == 1)
            await _feed_turn(lane)
            await _wait_until(lambda: events.count(("How are you", True)) == 1)
        finally:
            await lane.stop()

        final = [text for text, final in events if final]
        # Two boundaries, two finals, in order; the second turn's
        # interims carry none of the first turn's text.
        assert final == ["Hi", "How are you"]
        assert [text for text, final in events if not final] == [
            "Hi",
            "How",
            "How are you",
        ]
        # At least one commit per turn. Silence fed after a turn's
        # boundary is still audio the service has not committed, so the
        # input end may add one trailing commit of its own — that is the
        # package's trailing-speech contract, not a merged turn.
        await _wait_until(lambda: stt_server.commits >= 2)

    async def test_the_session_dials_the_default_model(self, captions, stt_server):
        events: list[tuple[str, bool]] = []
        lane = _build(captions, stt_server, events, [])
        try:
            await lane.start()
            await _feed_turn(lane)
            await _wait_until(lambda: any(final for _, final in events))
        finally:
            await lane.stop()
        (attempt,) = stt_server.upgrades
        assert attempt["model"] == DEFAULT_URUN_STT_MODEL
        assert attempt["intent"] == "transcription"

    async def test_a_model_override_rides_the_dial(self, captions):
        # The model kwarg reaches the connect URL, where uRun binds the
        # session — pinned with the other transcription model the prod
        # catalog lists.
        server = await FakeUrunRealtimeServer(
            model="parakeet-tdt-0.6b-v3:bf16", api_key=TEST_KEY
        ).start()
        try:
            events: list[tuple[str, bool]] = []
            errors: list[str] = []
            lane = captions.build_captions(
                api_key=TEST_KEY,
                base_url=server.url,
                model="parakeet-tdt-0.6b-v3:bf16",
                on_event=lambda text, final: events.append((text, final)),
                on_error=errors.append,
                vad_analyzer=ThresholdVAD(),
            )
            try:
                await lane.start()
                await _feed_turn(lane)
                await _wait_until(lambda: any(final for _, final in events))
            finally:
                await lane.stop()
            (attempt,) = server.upgrades
            assert attempt["model"] == "parakeet-tdt-0.6b-v3:bf16"
            assert errors == []
        finally:
            await server.close()


class TestIsolation:
    async def test_feed_never_blocks_behind_a_slow_endpoint(
        self, captions, stt_server, monkeypatch
    ):
        # The endpoint accepts and configures but consumes audio very
        # slowly: the caption lane backs up, the feed queue fills, and
        # the shortfall is reported — while feeding hundreds of chunks
        # still costs (almost) nothing.
        from urun_pipecat.stt import UrunSTTService

        original_send = UrunSTTService._ws_send

        async def slow_send(self, message):
            await asyncio.sleep(0.05)
            await original_send(self, message)

        monkeypatch.setattr(UrunSTTService, "_ws_send", slow_send)

        events: list[tuple[str, bool]] = []
        errors: list[str] = []
        lane = _build(captions, stt_server, events, errors)
        try:
            await lane.start()
            started = time.monotonic()
            for _ in range(400):
                lane.feed(_speak_chunk())
            elapsed = time.monotonic() - started
            # 400 chunks is 16 seconds of audio; the endpoint consumes it
            # at a fiftieth of real time. Feeding it must not wait behind
            # that.
            assert elapsed < 1.0
            await _wait_until(lambda: any("fell behind" in e for e in errors))
        finally:
            await lane.stop()
        assert lane._dropped > 0

    async def test_stop_is_bounded_when_the_endpoint_hangs(self, captions, stt_server, monkeypatch):
        # A websocket that never closes: teardown must not wait on it.
        from urun_pipecat.stt import UrunSTTService

        async def hang_disconnect(self):
            await asyncio.Event().wait()  # Never sets.

        monkeypatch.setattr(UrunSTTService, "_disconnect", hang_disconnect)

        events: list[tuple[str, bool]] = []
        lane = _build(captions, stt_server, events, [])
        try:
            await lane.start()
            started = time.monotonic()
            await lane.stop()
            elapsed = time.monotonic() - started
            # The graceful window plus the bounded cancel, with slack for
            # scheduling.
            assert elapsed < (captions.STOP_TIMEOUT_SECS + captions.STOP_CANCEL_SECS + 1.0)
        finally:
            await lane.stop()  # Idempotent: a no-op after the stop above.
        # The lane is single-shot after stop, and feeding it is a no-op.
        await lane.start()
        lane.feed(_speak_chunk())
        assert events == []

    async def test_an_unreachable_endpoint_fails_gracefully(self, captions):
        events: list[tuple[str, bool]] = []
        errors: list[str] = []
        lane = captions.build_captions(
            api_key=TEST_KEY,
            base_url="ws://127.0.0.1:1/v1/realtime",
            on_event=lambda text, final: events.append((text, final)),
            on_error=errors.append,
            vad_analyzer=ThresholdVAD(),
        )
        try:
            await lane.start()
            await _feed_turn(lane)
            await _wait_until(lambda: bool(errors), timeout=10.0)
            started = time.monotonic()
            await lane.stop()
            assert time.monotonic() - started < (
                captions.STOP_TIMEOUT_SECS + captions.STOP_CANCEL_SECS + 1.0
            )
        finally:
            await lane.stop()
        assert events == []  # No transcripts were fabricated.

    async def test_feed_before_start_and_after_stop_is_safe(self, captions, stt_server):
        events: list[tuple[str, bool]] = []
        lane = _build(captions, stt_server, events, [])
        lane.feed(_speak_chunk())  # Queued; delivered once started.
        lane.feed(b"")  # Empty chunks are ignored.
        try:
            await lane.start()
            await _feed_turn(lane)
            await _wait_until(lambda: any(final for _, final in events))
        finally:
            await lane.stop()
        lane.feed(_speak_chunk())  # Ignored, without raising.
        assert any(final for _, final in events)


def _stall_appends(monkeypatch):
    """Hold every audio append after configuration on a gate.

    The dial and its session configuration pass through; only audio is
    stalled, like a transcription endpoint that accepted the session and
    then stopped draining. Returns the gate that releases the appends.
    """
    from urun_pipecat.stt import UrunSTTService

    original_send = UrunSTTService._ws_send
    gate = asyncio.Event()

    async def stalled_send(self, message):
        if "input_audio_buffer" in str(message):
            await gate.wait()
        await original_send(self, message)

    monkeypatch.setattr(UrunSTTService, "_ws_send", stalled_send)
    return gate


class TestPipelineBacklog:
    """The pump bounds the audio queued across pipecat's unbounded
    inter-processor handoff, and a stalled send cannot hold ``stop``."""

    async def test_a_stalled_send_keeps_the_pipeline_backlog_bounded(
        self, captions, stt_server, monkeypatch
    ):
        gate = _stall_appends(monkeypatch)

        events: list[tuple[str, bool]] = []
        errors: list[str] = []
        lane = _build(captions, stt_server, events, errors)
        try:
            await lane.start()
            # Forty seconds of speech, faster than capture, into a send
            # that never takes audio: the pipeline's pending bound is
            # reached first, then the feed queue fills, then chunks
            # drop — with the shortfall reported exactly once.
            for _ in range(1000):
                lane.feed(_speak_chunk())
                await asyncio.sleep(0.002)
            await _wait_until(lambda: any("fell behind" in e for e in errors))
            assert sum("fell behind" in e for e in errors) == 1
            assert lane._dropped > 0
            # The audio stuck between the lane and the transcription
            # service stays at the cap, no matter how long the feed runs.
            assert lane._pipeline_pending_seconds() <= (
                captions.PIPELINE_PENDING_SECONDS + CHUNK_SECONDS + 0.2
            )
        finally:
            started = time.monotonic()
            await lane.stop()
            elapsed = time.monotonic() - started
            # Release the test's own gate: whatever send is still parked
            # on it unwinds with the (already closed) session instead of
            # outliving the test.
            gate.set()
        # The send is hung mid-flight: the graceful window expires and
        # the bounded cancel finishes the teardown.
        assert elapsed < (captions.STOP_TIMEOUT_SECS + captions.STOP_CANCEL_SECS + 1.0)

    async def test_the_pipeline_recovers_when_the_endpoint_catches_up(
        self, captions, stt_server, monkeypatch
    ):
        gate = _stall_appends(monkeypatch)

        events: list[tuple[str, bool]] = []
        errors: list[str] = []
        lane = _build(captions, stt_server, events, errors)
        try:
            await lane.start()
            for _ in range(1000):
                lane.feed(_speak_chunk())
                await asyncio.sleep(0.002)
            await _wait_until(lambda: any("fell behind" in e for e in errors))
            dropped_at_stall = lane._dropped
            gate.set()
            # The endpoint drains: the service takes the queued audio in,
            # the pump resumes, the feed queue empties, and no new drops
            # happen on the way back down.
            await _wait_until(
                lambda: lane._queue.empty()
                and lane._pipeline_pending_seconds() < 1.0,
                timeout=15.0,
            )
            await asyncio.sleep(0.2)
            assert lane._dropped == dropped_at_stall
            # A paced silence tail closes the held-back turn, so captions
            # still commit once the endpoint is live again.
            for _ in range(30):
                lane.feed(_silence_chunk())
                await asyncio.sleep(CHUNK_SECONDS)
            await _wait_until(lambda: any(final for _, final in events), timeout=10.0)
        finally:
            gate.set()  # A failed assert before the release must not hang teardown.
            started = time.monotonic()
            await lane.stop()
            # With the endpoint live again the teardown is quick, not a
            # bounded wait.
            assert time.monotonic() - started < 1.0

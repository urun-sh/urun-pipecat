#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for UrunSTTService.

Construction defaults and loud failures, the model-on-URL WebSocket
override (read from current settings at connect time), the
``session.update`` shape (model stripped, audio gated on
``session.updated``, boundary commits deferred until held-back audio
flushes, input end draining held-back speech before teardown), and the
parent event handlers driving interim/final transcript frames over a
recorded event sequence.

``TestEndToEndConsumer`` drives the service against a real local
``websockets`` server speaking uRun's realtime transcription wire: the
upgrade's auth and model refusals, the over-the-wire session
configuration, appended audio, the local-VAD commit, and the reply
events surfacing as Pipecat frames — for a single utterance, for
multi-utterance speech with a boundary per segment, and for trailing
speech committed at input end. ``TestHubWireRules`` pins the fake
server's encoding of the hosted session's refusals with a raw client.
"""

import asyncio
import base64
import json
from urllib.parse import parse_qs, quote, urlparse

import pytest
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.openai.stt import OpenAIRealtimeSTTService
from pipecat.services.websocket_service import WebsocketService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from websockets.asyncio.client import connect as websocket_connect
from websockets.asyncio.server import serve as websocket_serve
from websockets.datastructures import Headers
from websockets.http11 import Response

from urun_pipecat import (
    DEFAULT_URUN_STT_MODEL,
    URUN_REALTIME_URL,
    UrunSTTService,
)
from urun_pipecat.stt import _PENDING_AUDIO_MAX_BYTES, _PendingAudioOverflowError

PARENT_URI = f"{URUN_REALTIME_URL}?intent=transcription"
"""The URI the parent's ``_connect_websocket`` builds from ``_base_url``."""


class RecordingSocket:
    """A websocket that records each message the server would receive.

    The capture seam for wire-shape assertions: the service's
    ``_ws_send`` owns the send, so what reaches the socket is what
    left the service, post-strip, serialized.
    """

    def __init__(self):
        self.sent: list[dict] = []

    async def send(self, data):
        self.sent.append(json.loads(data))


async def _await_flush_hook(
    hook_started: asyncio.Event, flush: "asyncio.Task", hook: str
) -> None:
    """Wait for a patched hook that a flush task is meant to reach.

    The hook is raced against the flush so a failing case reports
    promptly: a regression that settles the flush without ever
    reaching the hook fails as soon as the flush settles, and one
    that hangs it fails at the timeout. On failure the losing tasks
    are cancelled and awaited first, so the case leaves nothing
    running; on success the flush stays suspended inside the hook
    for the test to release.
    """
    hook_wait = asyncio.create_task(hook_started.wait())
    done, _ = await asyncio.wait(
        {hook_wait, flush}, timeout=5.0, return_when=asyncio.FIRST_COMPLETED
    )
    if hook_wait in done:
        return
    for task in (hook_wait, flush):
        task.cancel()
    try:
        if flush in done:
            # Awaits the flush's own exception when it has one, so the
            # reported failure is the real one.
            flush.result()
            raise AssertionError(
                f"the flush returned without reaching the patched {hook}"
            )
        raise AssertionError(f"the flush hung before reaching the patched {hook}")
    finally:
        await asyncio.gather(hook_wait, flush, return_exceptions=True)


async def _connect_via_override(
    service: UrunSTTService, monkeypatch, uri: str = PARENT_URI
) -> tuple:
    """Call the overridden ``_websocket_connect`` as the parent does.

    Patches the parent method (where ``super()`` resolves) to record the
    URI and kwargs it receives, then calls the override with the
    parent-shaped URI and Authorization header.
    """
    calls: list[tuple] = []

    async def fake_connect(self, uri, **kwargs):
        calls.append((uri, kwargs))
        return object()

    monkeypatch.setattr(WebsocketService, "_websocket_connect", fake_connect)
    await service._websocket_connect(
        uri=uri,
        additional_headers={"Authorization": "Bearer urun_sk_x"},
    )
    ((call_uri, kwargs),) = calls
    return call_uri, kwargs


async def _session_update_audio_input(service: UrunSTTService, monkeypatch) -> dict:
    """Trigger ``session.created`` and return the session.update's audio.input.

    Captures at the socket so the full send chain — including the
    service's ``_ws_send`` override, which owns the send — runs before
    the message is recorded: what this helper returns is what the
    server would see.
    """
    socket = RecordingSocket()
    monkeypatch.setattr(service, "_websocket", socket)
    await service._handle_session_created({"type": "session.created"})
    (message,) = socket.sent
    return message["session"]["audio"]["input"]


class TestConstruction:
    async def test_missing_api_key_raises_at_construction(self, monkeypatch):
        monkeypatch.delenv("URUN_API_KEY", raising=False)
        with pytest.raises(ValueError, match="URUN_API_KEY"):
            UrunSTTService()

    async def test_api_key_from_env(self, monkeypatch):
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_env")
        service = UrunSTTService()
        assert service._settings.model == DEFAULT_URUN_STT_MODEL
        assert service._base_url == URUN_REALTIME_URL

    async def test_api_key_argument_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_env")
        service = UrunSTTService(api_key="urun_sk_arg")
        assert service._api_key == "urun_sk_arg"

    async def test_defaults(self):
        service = UrunSTTService(api_key="urun_sk_x")
        assert service._settings.model == DEFAULT_URUN_STT_MODEL
        assert service._settings.language == Language.EN
        assert service._base_url == URUN_REALTIME_URL
        assert service._turn_detection is False

    async def test_settings_delta_wins_over_defaults(self):
        service = UrunSTTService(
            api_key="urun_sk_x",
            settings=UrunSTTService.Settings(model="other-asr:fp16"),
        )
        assert service._settings.model == "other-asr:fp16"

    async def test_settings_delta_merges_over_urun_defaults(self, monkeypatch):
        # A delta must merge over the uRun defaults, not replace them: a
        # prompt-only delta keeps the uRun model and language defaults, and
        # a model-only delta keeps English.
        service = UrunSTTService(
            api_key="urun_sk_x",
            settings=UrunSTTService.Settings(prompt="focus on product names"),
        )
        audio_input = await _session_update_audio_input(service, monkeypatch)
        # The model never rides the session update — the session is
        # bound at upgrade time; it stays in settings, where the connect
        # URL reads it.
        assert "model" not in audio_input["transcription"]
        assert audio_input["transcription"]["language"] == "en"
        assert audio_input["transcription"]["prompt"] == "focus on product names"
        assert service._settings.model == DEFAULT_URUN_STT_MODEL

        model_only = UrunSTTService(
            api_key="urun_sk_x",
            settings=UrunSTTService.Settings(model="x:y"),
        )
        audio_input = await _session_update_audio_input(model_only, monkeypatch)
        assert "model" not in audio_input["transcription"]
        assert audio_input["transcription"]["language"] == "en"
        assert model_only._settings.model == "x:y"

    async def test_turn_detection_other_than_false_raises(self):
        with pytest.raises(ValueError, match="turn_detection"):
            UrunSTTService(api_key="urun_sk_x", turn_detection={"type": "server_vad"})
        with pytest.raises(ValueError, match="turn_detection"):
            UrunSTTService(api_key="urun_sk_x", turn_detection=None)

    @pytest.mark.parametrize("blank_model", [None, "", "   "])
    async def test_empty_resolved_model_raises_at_construction(self, blank_model):
        with pytest.raises(ValueError, match="needs a model id"):
            UrunSTTService(
                api_key="urun_sk_x",
                settings=UrunSTTService.Settings(model=blank_model),
            )


class TestWebsocketUrl:
    async def test_model_appended_to_parent_uri_and_headers_untouched(self, monkeypatch):
        service = UrunSTTService(api_key="urun_sk_x")

        uri, kwargs = await _connect_via_override(service, monkeypatch)

        assert uri == f"{PARENT_URI}&model=parakeet-tdt-0.6b-v3%3Abf16"
        assert kwargs["additional_headers"]["Authorization"] == "Bearer urun_sk_x"

    async def test_model_id_with_colon_and_slash_is_fully_encoded(self, monkeypatch):
        service = UrunSTTService(
            api_key="urun_sk_x",
            settings=UrunSTTService.Settings(model="org/nemotron:fp16"),
        )

        uri, _ = await _connect_via_override(service, monkeypatch)

        assert uri == f"{PARENT_URI}&model=org%2Fnemotron%3Afp16"

    async def test_model_read_from_current_settings_at_connect_time(self, monkeypatch):
        # uRun binds the session to its model at WebSocket upgrade time, so
        # the URL must carry the model as of the (re)connect — a settings
        # update after construction must not leave the old model on the URL.
        service = UrunSTTService(api_key="urun_sk_x")
        await service._update_settings(UrunSTTService.Settings(model="other-asr:fp16"))

        uri, _ = await _connect_via_override(service, monkeypatch)

        assert uri == f"{PARENT_URI}&model=other-asr%3Afp16"

    async def test_parent_uri_without_intent_still_dials_the_transcription_lane(self, monkeypatch):
        # The parent's spelling of the URL is its implementation detail: if a
        # future pipecat-ai drops (or renames) the intent parameter, the dial
        # must still carry the parameters the hub validates at admission.
        service = UrunSTTService(api_key="urun_sk_x")

        bare = URUN_REALTIME_URL
        uri, _ = await _connect_via_override(service, monkeypatch, uri=bare)

        assert uri == f"{bare}?intent=transcription&model=parakeet-tdt-0.6b-v3%3Abf16"

    async def test_stale_model_and_intent_params_are_replaced_not_duplicated(self, monkeypatch):
        # A parent URI that already carries a model (or a foreign intent)
        # must not produce a doubled or ambiguous query: the service's
        # settings own both parameters, and unrelated parameters pass
        # through untouched.
        service = UrunSTTService(api_key="urun_sk_x")

        uri, _ = await _connect_via_override(
            service,
            monkeypatch,
            uri=f"{URUN_REALTIME_URL}?intent=translation&model=stale-asr%3Afp16&trace=1",
        )

        query = parse_qs(urlparse(uri).query)
        assert query["intent"] == ["transcription"]
        assert query["model"] == [DEFAULT_URUN_STT_MODEL]
        assert query["trace"] == ["1"]

    async def test_unrelated_param_values_pass_through_byte_for_byte(self, monkeypatch):
        # An opaque value — e.g. a non-UTF-8 percent-octet — must survive
        # verbatim: the override filters and rebinds model/intent but never
        # decodes and re-encodes unrelated fields.
        service = UrunSTTService(api_key="urun_sk_x")

        uri, _ = await _connect_via_override(
            service,
            monkeypatch,
            uri=f"{URUN_REALTIME_URL}?intent=transcription&trace=%FF&sid=%C3%A9",
        )

        assert "trace=%FF" in uri
        assert "sid=%C3%A9" in uri
        assert "intent=transcription&model=parakeet-tdt-0.6b-v3%3Abf16" in uri

    @pytest.mark.parametrize("blank_model", [None, "", "   "])
    async def test_empty_current_model_raises_at_connect(self, monkeypatch, blank_model):
        service = UrunSTTService(api_key="urun_sk_x")
        service._settings.model = blank_model
        connected: list = []

        async def fake_connect(self, uri, **kwargs):
            connected.append(uri)

        monkeypatch.setattr(WebsocketService, "_websocket_connect", fake_connect)

        with pytest.raises(ValueError, match="needs a model id to connect"):
            await service._websocket_connect(uri=PARENT_URI)
        assert not connected


class TestRuntimeModelChange:
    @staticmethod
    def _fake_active_session(service: UrunSTTService, monkeypatch) -> list:
        """Pretend the service is connected with a ready, model-bound session.

        Captures what the socket receives — the ``_ws_send`` chain runs
        in full, and the messages arrive as the server would see them —
        and records the ``_disconnect``/``_connect`` sequence, returning
        both lists.
        """
        socket = RecordingSocket()
        service._websocket = socket
        service._session_ready = True

        reconnects: list[str] = []

        async def fake_disconnect():
            reconnects.append("disconnect")

        async def fake_connect():
            reconnects.append("connect")

        monkeypatch.setattr(service, "_disconnect", fake_disconnect)
        monkeypatch.setattr(service, "_connect", fake_connect)
        return socket.sent, reconnects

    async def test_model_change_reconnects_and_skips_session_update(self, monkeypatch):
        service = UrunSTTService(api_key="urun_sk_x")
        sent, reconnects = self._fake_active_session(service, monkeypatch)

        changed = await service._update_settings(UrunSTTService.Settings(model="other-asr:fp16"))
        assert changed["model"] == DEFAULT_URUN_STT_MODEL

        # The old socket is bound to the old model: no session.update may
        # ride on it, and the change must go through a fresh connection.
        assert sent == []
        assert reconnects == ["disconnect", "connect"]

        uri, _ = await _connect_via_override(service, monkeypatch)
        assert uri == f"{PARENT_URI}&model=other-asr%3Afp16"

    async def test_non_model_change_keeps_in_place_session_update(self, monkeypatch):
        service = UrunSTTService(api_key="urun_sk_x")
        sent, reconnects = self._fake_active_session(service, monkeypatch)

        await service._update_settings(UrunSTTService.Settings(prompt="focus on product names"))

        assert sent[0]["type"] == "session.update"
        assert (
            sent[0]["session"]["audio"]["input"]["transcription"]["prompt"]
            == "focus on product names"
        )
        assert reconnects == []

    @pytest.mark.parametrize("blank_model", [None, "", "   "])
    async def test_empty_model_delta_raises_and_leaves_session_alone(
        self, monkeypatch, blank_model
    ):
        # Pipecat treats model=None/""/"   " in a delta as an explicit
        # update; the session would be disconnected and the reconnect would
        # fail the empty-model check, leaving transcription dead. Fail
        # before anything is mutated instead.
        service = UrunSTTService(api_key="urun_sk_x")
        sent, reconnects = self._fake_active_session(service, monkeypatch)

        with pytest.raises(ValueError, match="needs a model id to connect"):
            await service._update_settings(UrunSTTService.Settings(model=blank_model))

        assert service._settings.model == DEFAULT_URUN_STT_MODEL
        assert service._session_ready is True
        assert sent == []
        assert reconnects == []


class TestSessionUpdate:
    """The over-the-wire session configuration, after the model strip.

    The capture sits on the socket, so the service's ``_ws_send``
    chain — strip included — runs in full: these assert what the server
    would receive.
    """

    async def test_session_update_matches_transcription_session(self, monkeypatch):
        service = UrunSTTService(api_key="urun_sk_x")

        socket = RecordingSocket()
        monkeypatch.setattr(service, "_websocket", socket)
        await service._handle_session_created({"type": "session.created"})

        (message,) = socket.sent
        assert message["type"] == "session.update"
        assert message["session"]["type"] == "transcription"
        audio_input = message["session"]["audio"]["input"]
        assert audio_input["format"] == {"type": "audio/pcm", "rate": 24000}
        # The session is bound to its model at upgrade time; naming one
        # here would have the update refused.
        assert "model" not in audio_input["transcription"]
        assert audio_input["transcription"]["language"] == "en"
        assert audio_input["turn_detection"] is None


    async def test_strip_reaches_the_flat_transcription_shape(self, monkeypatch):
        # Pipecat sends the nested shape today; the flat shape is the
        # same field under another name, and both must leave the wire.
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_update")
        service = UrunSTTService()
        socket = RecordingSocket()
        monkeypatch.setattr(service, "_websocket", socket)
        await service._ws_send(
            {
                "type": "session.update",
                "session": {
                    "input_audio_transcription": {"model": "other-asr:fp16", "language": "en"}
                },
            }
        )

        (message,) = socket.sent
        flat = message["session"]["input_audio_transcription"]
        assert "model" not in flat
        assert flat["language"] == "en"


class TestPreReadyAudioGate:
    """Audio held back until ``session.updated``, then flushed in order.

    An append that reaches the server before the session.update locks
    the session as plain realtime and no transcript ever arrives, so
    audio is queued client-side; the boundary commit that outruns the
    queue must wait for it too, or the server would finalize nothing.
    """

    @staticmethod
    async def _capture_sends(service: UrunSTTService, monkeypatch) -> list[tuple]:
        """Capture what the flush hands the parent, skipping the wire.

        The parent's ``_send_audio`` resamples on some Pipecat versions
        and only encodes on others, and both it and the commit need a
        live pipeline state a bare service lacks; these tests assert
        queueing semantics, so they record the boundary of the override
        instead: what the parent would have been asked to send, in
        order, tagged by kind.
        """
        sent: list[tuple] = []

        async def capture_send_audio(self, audio):
            sent.append(("append", audio))

        async def capture_commit(self):
            sent.append(("commit", None))

        monkeypatch.setattr(OpenAIRealtimeSTTService, "_send_audio", capture_send_audio)
        monkeypatch.setattr(OpenAIRealtimeSTTService, "_commit_audio_buffer", capture_commit)
        return sent

    async def test_audio_before_session_updated_is_queued_then_flushed(self, monkeypatch):
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_gate")
        service = UrunSTTService()
        sent = await self._capture_sends(service, monkeypatch)
        service._session_ready = False

        await service._send_audio(b"aa")
        await service._send_audio(b"bb")
        assert sent == [], "the server must not see an append before session.updated"

        await service._handle_session_updated({"type": "session.updated"})

        assert sent == [("append", b"aa"), ("append", b"bb")]

    async def test_boundary_commit_before_ready_defers_until_flushed(self, monkeypatch):
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_gate")
        service = UrunSTTService()
        sent = await self._capture_sends(service, monkeypatch)
        service._session_ready = False

        # A VAD stop fires while the session is still configuring and the
        # turn's speech is still client-side.
        await service._send_audio(b"aa")
        await service._commit_audio_buffer()
        assert sent == []

        await service._handle_session_updated({"type": "session.updated"})

        assert sent == [("append", b"aa"), ("commit", None)]

    async def test_two_boundaries_before_ready_keep_separate_turns(self, monkeypatch):
        # Two VAD stops while the session is still configuring must not
        # merge into one turn: each boundary is queued behind its own
        # audio, and the flush commits after each, in order.
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_gate")
        service = UrunSTTService()
        sent = await self._capture_sends(service, monkeypatch)
        service._session_ready = False

        await service._send_audio(b"aa")
        await service._commit_audio_buffer()
        await service._send_audio(b"bb")
        await service._commit_audio_buffer()
        assert sent == []

        await service._handle_session_updated({"type": "session.updated"})

        assert sent == [
            ("append", b"aa"),
            ("commit", None),
            ("append", b"bb"),
            ("commit", None),
        ]

    async def test_live_append_cannot_overtake_held_back_audio(self, monkeypatch):
        # The gate holds new appends behind an unflushed queue, so audio
        # reaches the server in the order it was spoken.
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_gate")
        service = UrunSTTService()
        sent = await self._capture_sends(service, monkeypatch)
        service._session_ready = False

        await service._send_audio(b"first")
        service._session_ready = True
        await service._send_audio(b"second")

        await service._handle_session_updated({"type": "session.updated"})

        assert sent == [("append", b"first"), ("append", b"second")]

    async def test_live_audio_during_a_deferred_commit_is_committed_at_input_end(
        self, monkeypatch
    ):
        # Audio that arrives while a flush step is in flight must survive
        # the step's bookkeeping. The entry stays queued until its send
        # or commit completes, so the new speech queues behind it in
        # order — and the commit's uncommitted-audio reset, computed
        # once the commit returns, cannot clobber it back to False and
        # leave it outside every later commit.
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_gate")
        service = UrunSTTService()
        sent = await self._capture_sends(service, monkeypatch)
        service._session_ready = False

        await service._send_audio(b"aa")
        await service._commit_audio_buffer()

        # The flush reaches the deferred boundary commit and suspends
        # inside it; live audio arrives while the commit is in flight.
        commit_started = asyncio.Event()
        commit_release = asyncio.Event()

        async def slow_commit(self):
            sent.append(("commit", None))
            commit_started.set()
            await commit_release.wait()

        monkeypatch.setattr(OpenAIRealtimeSTTService, "_commit_audio_buffer", slow_commit)
        flush = asyncio.create_task(
            service._handle_session_updated({"type": "session.updated"})
        )
        await _await_flush_hook(commit_started, flush, "commit")

        try:
            await service._send_audio(b"live")
            commit_release.set()
            await flush
        except BaseException:
            # The flush is still mid-commit in this window; a failure
            # must not leave it running unobserved.
            flush.cancel()
            await asyncio.gather(flush, return_exceptions=True)
            raise

        # Input end: the speech that arrived mid-commit is still
        # uncommitted, so it gets the input-end commit.
        stopped = await TestInputEndDrain._capture_parent_stop(service, monkeypatch)
        await service.stop(EndFrame())

        assert sent == [
            ("append", b"aa"),
            ("commit", None),
            ("append", b"live"),
            ("commit", None),
        ]
        assert len(stopped) == 1
        assert not service._pending_audio
        assert not service._uncommitted_audio

    async def test_stalled_session_fails_loudly_instead_of_queueing_forever(self, monkeypatch):
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_gate")
        service = UrunSTTService()
        sent = await self._capture_sends(service, monkeypatch)
        service._session_ready = False

        chunk = b"a" * 1_000_000
        with pytest.raises(RuntimeError, match="did not become ready"):
            for _ in range(4):
                await service._send_audio(chunk)
        assert sent == []

        # The chunk that would pass the cap was never retained, and the
        # frame processor keeps delivering frames after the error, so
        # continued input must not grow the backlog.
        held = service._pending_audio_bytes
        assert held <= _PENDING_AUDIO_MAX_BYTES
        for _ in range(3):
            with pytest.raises(RuntimeError, match="did not become ready"):
                await service._send_audio(chunk)
        assert service._pending_audio_bytes == held

        # Once the cap has tripped, even a frame that would fit keeps
        # raising: a session that overflowed is not a bucket the
        # pipeline can keep topping up, and a small-enough chunk after
        # the failure must not slide under a bytes-only check.
        assert service._pending_overflow
        with pytest.raises(RuntimeError, match="did not become ready"):
            await service._send_audio(b"tiny")
        assert service._pending_audio_bytes == held
        assert sent == []

    async def test_overflow_latch_clears_when_the_queue_drains(self, monkeypatch):
        # The latch punishes a dead session, not a recovering one: once
        # ``session.updated`` arrives and the queue drains, the failure
        # state is gone — held-back speech flushes and new audio sends
        # direct, with no lingering raise.
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_gate")
        service = UrunSTTService()
        sent = await self._capture_sends(service, monkeypatch)
        service._session_ready = False

        chunk = b"a" * 1_000_000
        for _ in range(2):
            await service._send_audio(chunk)
        with pytest.raises(RuntimeError, match="did not become ready"):
            await service._send_audio(chunk)
        assert service._pending_overflow

        await service._handle_session_updated({"type": "session.updated"})

        assert not service._pending_overflow
        assert sent == [("append", chunk), ("append", chunk)]

        # The recovered session takes new speech the direct way.
        await service._send_audio(b"fresh")
        assert sent == [("append", chunk), ("append", chunk), ("append", b"fresh")]

    async def test_failed_drain_step_keeps_the_entry_queued_for_recovery(self, monkeypatch):
        # Both supported Pipecat versions report a failed websocket
        # send through ``push_error`` and return without raising, so a
        # completed drain step is not a delivered one. The failed entry
        # — and every boundary queued behind it — must stay queued: a
        # reconnect's ``session.updated`` re-runs the drain and delivers
        # it on the new session, and an input end that never sees that
        # recovery fails loudly instead of dropping the speech
        # silently.
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_gate")
        service = UrunSTTService()
        # The parent's real send chain runs below, and its 1.11 floor
        # resamples with the service's rate; a live pipeline would set
        # it from the transport's audio-in rate.
        service._sample_rate = 24_000
        service._session_ready = False

        # push_error builds an ErrorFrame and pushes it upstream, which
        # needs a live pipeline; record it at the base class instead.
        # The service's own override still runs first — it is the flag
        # the drain reads — so the failure signal stays under test.
        pushed: list[str] = []

        async def record_push_error(self, error_msg, **kwargs):
            pushed.append(error_msg)

        monkeypatch.setattr(FrameProcessor, "push_error", record_push_error)

        class DeadSocket:
            async def send(self, data):
                raise ConnectionResetError("socket closed")

        monkeypatch.setattr(service, "_websocket", DeadSocket())

        await service._send_audio(b"aa")
        await service._commit_audio_buffer()
        await service._handle_session_updated({"type": "session.updated"})

        # The append failed at the socket: nothing was popped or
        # counted as delivered — the boundary marker still queues
        # behind the chunk it closes — and the transport failure was
        # reported through the parent's error channel.
        assert list(service._pending_audio) == [b"aa", None]
        assert service._pending_audio_bytes == 2
        assert service._uncommitted_audio
        assert pushed, "the parent reported the transport failure through push_error"

        # The recovered session re-runs the drain — every reconnect
        # re-sends session.update — and the queue delivers in order.
        class AliveSocket:
            def __init__(self):
                self.sent: list[str] = []

            async def send(self, data):
                self.sent.append(data)

        alive = AliveSocket()
        monkeypatch.setattr(service, "_websocket", alive)
        await service._handle_session_updated({"type": "session.updated"})

        assert not service._pending_audio
        assert not service._uncommitted_audio
        sent_types = {json.loads(message)["type"] for message in alive.sent}
        assert sent_types == {"input_audio_buffer.append", "input_audio_buffer.commit"}

    async def test_a_failed_direct_send_is_not_counted_as_sent(self, monkeypatch):
        # A failed websocket send is reported through ``push_error`` and
        # returns without raising on both supported Pipecat versions. A
        # direct send — the input task's own path, once the session is
        # configured — must not count that audio as sent: the endpoint
        # never took it, so a feeder comparing against
        # ``consumed_audio_seconds`` would see a backlog that is not
        # there and never hold itself back.
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_gate")
        service = UrunSTTService()
        # The parent's real send chain runs below; a live pipeline would
        # set the rate from the transport's audio-in rate.
        service._sample_rate = 24_000
        service._session_ready = True

        pushed: list[str] = []

        async def record_push_error(self, error_msg, **kwargs):
            pushed.append(error_msg)

        monkeypatch.setattr(FrameProcessor, "push_error", record_push_error)

        class DeadSocket:
            async def send(self, data):
                raise ConnectionResetError("socket closed")

        monkeypatch.setattr(service, "_websocket", DeadSocket())
        await service._send_audio(b"aa")
        assert pushed, "the parent reported the transport failure through push_error"
        assert service.consumed_audio_seconds == 0.0

        class AliveSocket:
            def __init__(self):
                self.sent: list[bytes] = []

            async def send(self, data):
                self.sent.append(data)

        monkeypatch.setattr(service, "_websocket", AliveSocket())
        await service._send_audio(b"bb")
        # The delivered send counts: two bytes of mono s16le at the
        # send rate.
        assert service.consumed_audio_seconds == pytest.approx(2 / (24_000 * 2))

    async def test_a_send_in_the_disconnect_window_is_not_counted_as_sent(self, monkeypatch):
        # The parent's send returns without raising — and without
        # reporting anything — when teardown has started or the socket
        # is already gone: no send happens and no error is reported.
        # The wrapper owns the send, so it sees that silence for what
        # it is: the audio never left, and counting it would leave a
        # feeder watching a backlog that can never resolve.
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_gate")
        service = UrunSTTService()
        service._sample_rate = 24_000
        service._session_ready = True

        socket = RecordingSocket()
        monkeypatch.setattr(service, "_websocket", socket)
        service._disconnecting = True
        await service._send_audio(b"aa")
        assert socket.sent == []
        assert service.consumed_audio_seconds == 0.0

        # The same silence when the socket is simply gone.
        service._disconnecting = False
        monkeypatch.setattr(service, "_websocket", None)
        await service._send_audio(b"bb")
        assert service.consumed_audio_seconds == 0.0

    async def test_concurrent_cap_error_cannot_fail_a_delivered_step(self, monkeypatch):
        # While the drain awaits a step's send, the frame task can trip
        # the held-back cap — the pipeline is still pumping frames — and
        # the parent reports that exception through this same push_error
        # hook, from the frame task's own context. It must not fail the
        # in-flight step: the step's bytes went out, so a false failure
        # would re-send them as duplicate speech on the next drain, and
        # the early return would leave the overflow latch set — a
        # healthy session wedged until a reconnect. The cap error is
        # skipped for the drain's flag (it is not a transport failure;
        # the drain never runs the held-back path that raises it) while
        # still flowing to the parent's error channel untouched.
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_gate")
        service = UrunSTTService()
        service._sample_rate = 24_000
        service._session_ready = False

        pushed: list[str] = []

        async def record_push_error(self, error_msg, **kwargs):
            pushed.append(error_msg)

        monkeypatch.setattr(FrameProcessor, "push_error", record_push_error)

        chunk = b"a" * 1_000_000
        for _ in range(2):
            await service._send_audio(chunk)
        with pytest.raises(RuntimeError, match="did not become ready"):
            await service._send_audio(chunk)
        assert service._pending_overflow

        class NoisyAliveSocket:
            def __init__(self):
                self.sent: list[str] = []

            async def send(self, data):
                # The frame task's cap error lands mid-step, reported
                # exactly as the parent's frame-processor catch reports
                # it: same hook, another task's context.
                await service.push_error(
                    error_msg="Uncaught exception: uRun cap",
                    exception=_PendingAudioOverflowError("uRun cap tripped"),
                )
                self.sent.append(data)

        socket = NoisyAliveSocket()
        monkeypatch.setattr(service, "_websocket", socket)

        await service._handle_session_updated({"type": "session.updated"})

        # Every entry delivered exactly once — no duplicate append —
        # the latch cleared so the session takes speech again, and both
        # cap reports still reached the parent's error channel.
        appends = [
            message
            for message in socket.sent
            if json.loads(message)["type"] == "input_audio_buffer.append"
        ]
        assert len(appends) == 2
        assert not service._pending_audio
        assert not service._pending_overflow
        assert pushed == ["Uncaught exception: uRun cap", "Uncaught exception: uRun cap"]
        await service._send_audio(b"fresh")
        assert not service._pending_audio

    async def test_concurrent_session_error_still_fails_the_drain_step(self, monkeypatch):
        # The exemption is deliberately narrow: an error the service
        # cannot attribute — here a session-level failure the parent
        # reports while the drain's send is in flight, with no exception
        # payload to recognize — still fails the step, because the
        # alternative is popping an entry whose delivery is in doubt.
        # The entry stays queued (peeked, not popped), the latch keeps
        # guarding the backlog, and the reconnect's ``session.updated``
        # re-runs the drain and delivers every byte.
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_gate")
        service = UrunSTTService()
        service._sample_rate = 24_000
        service._session_ready = False

        pushed: list[str] = []

        async def record_push_error(self, error_msg, **kwargs):
            pushed.append(error_msg)

        monkeypatch.setattr(FrameProcessor, "push_error", record_push_error)

        chunk = b"a" * 1_000_000
        for _ in range(2):
            await service._send_audio(chunk)
        with pytest.raises(RuntimeError, match="did not become ready"):
            await service._send_audio(chunk)
        assert service._pending_overflow

        class DyingSessionSocket:
            def __init__(self):
                self.sent: list[str] = []

            async def send(self, data):
                # Mid-step, the receive task reports the session dying —
                # the parent's disconnect notice carries no exception,
                # which is the point: nothing to attribute by.
                await service.push_error(error_msg="Websocket disconnected")
                self.sent.append(data)

        monkeypatch.setattr(service, "_websocket", DyingSessionSocket())

        await service._handle_session_updated({"type": "session.updated"})

        assert list(service._pending_audio) == [chunk, chunk]
        assert service._pending_overflow
        assert pushed == ["Websocket disconnected"]

        # The reconnect delivers the queue — no byte lost, none doubled.
        class AliveSocket:
            def __init__(self):
                self.sent: list[str] = []

            async def send(self, data):
                self.sent.append(data)

        alive = AliveSocket()
        monkeypatch.setattr(service, "_websocket", alive)
        await service._handle_session_updated({"type": "session.updated"})
        assert not service._pending_audio
        assert not service._pending_overflow
        appends = [
            message
            for message in alive.sent
            if json.loads(message)["type"] == "input_audio_buffer.append"
        ]
        assert len(appends) == 2

    async def test_a_concurrent_send_cannot_clear_a_drain_step_failure(self, monkeypatch):
        # The drain judges a step by signals no other task can reset:
        # the step's own send outcome and a monotonic error count. The
        # regression this pins: the drain's failure used to be a shared
        # boolean that every send cleared before its attempt, so a send
        # completing while the failed step's error was still being
        # reported through the awaited ``push_error`` cleared it between
        # the failure and the drain's check — and the drain popped the
        # rejected entry as delivered, losing the speech and
        # acknowledging bytes the endpoint never took.
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_gate")
        service = UrunSTTService()
        service._sample_rate = 24_000
        service._session_ready = False

        pushed: list[str] = []
        concurrent: list[str] = []

        class LiveSocket:
            async def send(self, data):
                concurrent.append(data)

        async def record_push_error(self, error_msg, **kwargs):
            if kwargs.get("exception") is not None:
                # A send on another task completes while this error is
                # still being reported: exactly the interleaving that
                # used to clear the shared flag before the drain could
                # read it. It rides a live connection — the other task
                # had a working socket when it started.
                monkeypatch.setattr(service, "_websocket", LiveSocket())
                await service._ws_send(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(b"zz").decode(),
                    }
                )
            pushed.append(error_msg)

        monkeypatch.setattr(FrameProcessor, "push_error", record_push_error)

        class DeadSocket:
            async def send(self, data):
                raise ConnectionResetError("socket closed")

        monkeypatch.setattr(service, "_websocket", DeadSocket())

        await service._send_audio(b"aa")
        await service._commit_audio_buffer()
        await service._handle_session_updated({"type": "session.updated"})

        # The failed entry stayed queued for the reconnect's drain, and
        # the only acknowledged bytes are the concurrent send's — the
        # rejected append was neither popped nor counted.
        assert concurrent, "the concurrent send ran inside the error report"
        assert list(service._pending_audio) == [b"aa", None]
        assert service._pending_audio_bytes == 2
        assert service._uncommitted_audio
        assert pushed
        assert service.consumed_audio_seconds == pytest.approx(2 / (24_000 * 2))


class TestInputEndDrain:
    """Input end waits, bounded, for a late session configuration.

    ``EndFrame`` tears the connection down, and audio still held back
    at that point can never reach the server. The shutdown gives a
    late ``session.updated`` a short window to flush and commit it, and
    fails loudly when the window expires instead of dropping speech in
    silence.
    """

    @staticmethod
    async def _capture_parent_stop(service: UrunSTTService, monkeypatch) -> list:
        """Capture the parent teardown, which needs a live pipeline."""
        stopped: list[EndFrame] = []

        async def capture_stop(self, frame: EndFrame):
            stopped.append(frame)

        monkeypatch.setattr(OpenAIRealtimeSTTService, "stop", capture_stop)
        return stopped

    async def test_held_back_audio_flushes_when_the_session_configures_late(
        self, monkeypatch
    ):
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_gate")
        service = UrunSTTService()
        sent = await TestPreReadyAudioGate._capture_sends(service, monkeypatch)
        stopped = await self._capture_parent_stop(service, monkeypatch)
        service._session_ready = False

        await service._send_audio(b"aa")
        await service._commit_audio_buffer()

        # The session configures while the input-end shutdown waits.
        async def configure_late():
            await asyncio.sleep(0.05)
            await service._handle_session_updated({"type": "session.updated"})

        config_task = asyncio.create_task(configure_late())
        await service.stop(EndFrame())
        await config_task

        # The held-back turn reached the server as its own committed
        # turn, nothing was left behind, and the teardown ran last.
        assert sent == [("append", b"aa"), ("commit", None)]
        assert len(stopped) == 1
        assert not service._pending_audio
        assert not service._uncommitted_audio

    async def test_dead_session_fails_loudly_at_input_end(self, monkeypatch):
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_gate")
        monkeypatch.setattr("urun_pipecat.stt._INPUT_END_DRAIN_TIMEOUT", 0.1)
        service = UrunSTTService()
        sent = await TestPreReadyAudioGate._capture_sends(service, monkeypatch)
        stopped = await self._capture_parent_stop(service, monkeypatch)
        service._session_ready = False

        await service._send_audio(b"aa")

        with pytest.raises(RuntimeError, match="did not become ready"):
            await service.stop(EndFrame())

        # The teardown still ran, and the held-back speech never left.
        assert len(stopped) == 1
        assert sent == []
        assert service._pending_audio_bytes == len(b"aa")

    async def test_input_end_during_a_flush_send_waits_for_the_send(self, monkeypatch):
        # An input end that lands while the flush is mid-send must not
        # see an empty queue: the chunk stays queued until its send
        # completes — peeked, not popped — so the drain window waits
        # for it instead of tearing the connection down under the
        # in-flight audio and losing it.
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_gate")
        service = UrunSTTService()
        sent = await TestPreReadyAudioGate._capture_sends(service, monkeypatch)
        stopped = await self._capture_parent_stop(service, monkeypatch)
        service._session_ready = False

        await service._send_audio(b"aa")

        # The flush begins and suspends inside the queued append's send.
        send_started = asyncio.Event()
        send_release = asyncio.Event()

        async def slow_send(self, audio):
            sent.append(("append", audio))
            send_started.set()
            await send_release.wait()

        monkeypatch.setattr(OpenAIRealtimeSTTService, "_send_audio", slow_send)
        flush = asyncio.create_task(
            service._handle_session_updated({"type": "session.updated"})
        )
        await _await_flush_hook(send_started, flush, "send")

        # Input end lands while the send is in flight; the queue still
        # holds the chunk, so the shutdown's drain window waits.
        stop_task = asyncio.create_task(service.stop(EndFrame()))
        try:
            await asyncio.sleep(0.05)
            assert not stop_task.done(), "the drain window must wait out the in-flight send"

            send_release.set()
            await flush
            await stop_task
        except BaseException:
            # A failure inside the window must not leave the drain or
            # the flush running unobserved.
            for task in (stop_task, flush):
                task.cancel()
            await asyncio.gather(stop_task, flush, return_exceptions=True)
            raise

        # The send completed ahead of the teardown, the input-end commit
        # closed the turn, and the teardown ran last.
        assert sent == [("append", b"aa"), ("commit", None)]
        assert len(stopped) == 1
        assert not service._pending_audio
        assert not service._uncommitted_audio


class TestTranscriptFrames:
    async def test_recorded_event_sequence_yields_interim_then_final(self, monkeypatch):
        service = UrunSTTService(api_key="urun_sk_x")
        frames: list = []

        async def capture_push_frame(frame, direction=None):
            frames.append(frame)

        monkeypatch.setattr(service, "push_frame", capture_push_frame)

        await service._handle_session_created({"type": "session.created"})
        await service._handle_session_updated({"type": "session.updated"})
        await service._handle_transcription_delta(
            {
                "type": "conversation.item.input_audio_transcription.delta",
                "delta": "Hello",
            }
        )
        await service._handle_transcription_delta(
            {
                "type": "conversation.item.input_audio_transcription.delta",
                "delta": " there",
            }
        )
        await service._handle_transcription_completed(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "transcript": "Hello there",
            }
        )

        assert [type(f) for f in frames] == [
            InterimTranscriptionFrame,
            InterimTranscriptionFrame,
            TranscriptionFrame,
        ]
        assert frames[0].text == "Hello"
        assert frames[1].text == " there"
        assert frames[2].text == "Hello there"


class FakeUrunRealtimeServer:
    """A real local WebSocket server speaking uRun's realtime transcription wire.

    The front door refuses before the upgrade completes: a bearer key other
    than the bound one answers 401, a model (or intent) other than the bound
    one answers 404 — the refusals a consumer must observe, never silence.
    A session that upgrades is driven end to end, under the same rules the
    hosted session enforces:

    - ``session.created`` on connect; a ``session.update`` whose
      transcription configuration names a model is refused with a typed
      error and no ``session.updated`` — the session is already bound to
      the model on its connect URL.
    - An ``input_audio_buffer.append`` that arrives before any
      ``session.update`` locks the session as plain realtime; the
      transcription-typed update is then refused the same way.
    - On ``input_audio_buffer.commit`` the next scripted utterance streams
      back: its deltas, then the completed transcript. An exhausted
      script answers nothing, like a server with nothing buffered.
    - With ``stall_session_updated`` set, the update is accepted but
      never acknowledged — a session that never configures — so the
      client's held-back speech meets the input-end drain window.
    - With ``refuse_with`` set to an HTTP status, even a valid key and
      model are refused with that status — the payment/quota refusal a
      hosted endpoint answers with 402 — while the attempt still counts
      in ``upgrades``.
    """

    def __init__(self, *, model: str, api_key: str, refuse_with: int | None = None) -> None:
        self.model = model
        self.api_key = api_key
        self.refuse_with = refuse_with
        self.upgrades: list[dict] = []
        self.session_updates: list[dict] = []
        self.appended_audio: list[bytes] = []
        self.commits = 0
        self.errors: list[dict] = []
        self.utterances: list[tuple[list[str], str]] = [(["Hello", " there"], "Hello there")]
        self.stall_session_updated = False
        self._locked_plain = False
        self._server = None

    async def start(self) -> "FakeUrunRealtimeServer":
        self._server = await websocket_serve(
            self._session, "127.0.0.1", 0, process_request=self._admit
        )
        return self

    @property
    def url(self) -> str:
        host, port = self._server.sockets[0].getsockname()[:2]
        return f"ws://{host}:{port}/v1/realtime"

    async def close(self) -> None:
        if self._server is not None:
            # close() only schedules the shutdown; wait for the listener and
            # the connection handlers (including after a failed test) so the
            # teardown cannot leave them running behind the fixture.
            self._server.close()
            await self._server.wait_closed()

    async def _admit(self, connection, request) -> Response | None:
        """The front door: record the upgrade attempt, refuse the bad ones."""
        query = {key: value[0] for key, value in parse_qs(urlparse(request.path).query).items()}
        auth = request.headers.get("Authorization")
        self.upgrades.append(
            {"auth": auth, "model": query.get("model"), "intent": query.get("intent")}
        )
        if auth != f"Bearer {self.api_key}":
            return Response(401, "Unauthorized", Headers(), b"{}")
        if query.get("intent") != "transcription" or query.get("model") != self.model:
            return Response(404, "Not Found", Headers(), b"{}")
        if self.refuse_with is not None:
            return Response(self.refuse_with, "Refused", Headers(), b"{}")
        return None

    async def _session(self, websocket) -> None:
        await websocket.send(json.dumps({"type": "session.created", "session": {}}))
        async for raw in websocket:
            event = json.loads(raw)
            kind = event.get("type")
            if kind == "session.update":
                session = event.get("session") or {}
                transcription = (session.get("audio") or {}).get("input", {}).get("transcription")
                flat = session.get("input_audio_transcription")
                model_claim = None
                if isinstance(transcription, dict) and "model" in transcription:
                    model_claim = transcription["model"]
                elif isinstance(flat, dict) and "model" in flat:
                    model_claim = flat["model"]
                if model_claim is not None:
                    await self._refuse_update(
                        websocket,
                        "input_audio_transcription.model",
                        "the session is bound to its model at upgrade time; a session.update "
                        "must not name one",
                    )
                elif self._locked_plain:
                    await self._refuse_update(
                        websocket,
                        "session.type",
                        "audio appended before the session was configured locked the session "
                        "as a plain realtime session; the transcription update is refused",
                    )
                else:
                    self.session_updates.append(event)
                    if not self.stall_session_updated:
                        await websocket.send(json.dumps({"type": "session.updated"}))
            elif kind == "input_audio_buffer.append":
                if not self.session_updates:
                    self._locked_plain = True
                self.appended_audio.append(base64.b64decode(event["audio"]))
            elif kind == "input_audio_buffer.commit":
                self.commits += 1
                if self.utterances:
                    deltas, final_text = self.utterances.pop(0)
                    for delta in deltas:
                        await websocket.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.delta",
                                    "delta": delta,
                                }
                            )
                        )
                    await websocket.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": final_text,
                            }
                        )
                    )

    async def _refuse_update(self, websocket, param: str, message: str) -> None:
        """Answer a session.update with a typed error, never silence."""
        error = {
            "type": "error",
            "code": "unsupported_field",
            "param": param,
            "message": message,
        }
        self.errors.append(error)
        await websocket.send(json.dumps(error))


@pytest.fixture
async def realtime_server():
    """uRun's realtime transcription lane, as a real local WebSocket server."""
    server = await FakeUrunRealtimeServer(
        model=DEFAULT_URUN_STT_MODEL, api_key="urun_sk_e2e"
    ).start()
    yield server
    await server.close()


async def _wait_until(predicate, tries: int = 20, delay: float = 0.05) -> None:
    """Give the server's coroutine a beat to record what it received.

    The server records events in its own task; assertions about them run
    in the test's, which can land first after a teardown.
    """
    for _ in range(tries):
        if predicate():
            return
        await asyncio.sleep(delay)


def _bound_uri(server: FakeUrunRealtimeServer) -> str:
    """The upgrade URL the front door admits: intent and model bound."""
    return f"{server.url}?intent=transcription&model={quote(DEFAULT_URUN_STT_MODEL, safe='')}"


def _capture_pushed_error_frames(service: UrunSTTService, monkeypatch) -> list:
    """Record ErrorFrames as ``push_error_frame`` is called, before teardown.

    An ErrorFrame pushed out of ``stop`` rides the pipeline while the
    EndFrame's teardown is already cancelling tasks, so it can lose the
    race to a collector at the pipeline's edge. Pipeline observers are
    no deterministic alternative: both supported Pipecat versions wrap
    them in a queue-draining proxy whose task teardown cancels without
    draining. Wrapping the push itself records synchronously — inside
    ``stop``, ahead of any teardown — the deterministic place to assert
    the frame left the service.
    """
    pushed: list[ErrorFrame] = []
    original = service.push_error_frame

    async def record(error, *args, **kwargs):
        pushed.append(error)
        return await original(error, *args, **kwargs)

    monkeypatch.setattr(service, "push_error_frame", record)
    return pushed


class TestEndToEndConsumer:
    """The service end to end against a real local transcription server.

    The tests above pin the adapter's overrides in isolation with recorded
    events; these drive ``UrunSTTService`` through a real ``websockets``
    connection, so a contract change on either side of the wire fails here
    rather than in a customer's pipeline.
    """

    async def test_live_wire_transcription_yields_interim_then_final(self, realtime_server):
        audio = bytes(range(256)) * 8
        service = UrunSTTService(
            api_key=realtime_server.api_key,
            base_url=realtime_server.url,
            reconnect_backoff_min_wait=0.05,
            reconnect_backoff_max_wait=0.1,
        )

        down, up = await run_test(
            service,
            frames_to_send=[
                InputAudioRawFrame(audio=audio, sample_rate=24000, num_channels=1),
                VADUserStoppedSpeakingFrame(),
                # A beat for the server's reply events to reach the receive
                # loop before EndFrame tears the pipeline down.
                SleepFrame(sleep=0.5),
            ],
            # The pipeline runs at the session's PCM rate, so the audio
            # reaches the server verbatim, with no resampler in between on
            # either supported Pipecat version.
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
            send_end_frame=True,
            start_timeout=5.0,
        )

        # The upgrade carried the org key as a bearer and the bound model on
        # the URL — uRun binds the session to its model at upgrade time.
        (attempt,) = realtime_server.upgrades
        assert attempt["auth"] == f"Bearer {realtime_server.api_key}"
        assert attempt["intent"] == "transcription"
        assert attempt["model"] == DEFAULT_URUN_STT_MODEL

        # The session was configured over the wire, exactly once.
        (update,) = realtime_server.session_updates
        assert update["type"] == "session.update"
        assert update["session"]["type"] == "transcription"
        audio_input = update["session"]["audio"]["input"]
        assert audio_input["format"] == {"type": "audio/pcm", "rate": 24000}
        # The fake refuses an update that names a model (the session is
        # bound at upgrade time) — no session.updated, no transcript — so
        # the fact this update was accepted proves the strip happened.
        assert "model" not in audio_input["transcription"]
        assert audio_input["transcription"]["language"] == "en"
        assert audio_input["turn_detection"] is None

        # The audio reached the server verbatim, and the pipeline's local VAD
        # commit did too (uRun offers no server-side VAD on this session).
        assert realtime_server.appended_audio == [audio]
        assert realtime_server.commits == 1

        # The reply events surfaced as Pipecat frames: interim deltas as they
        # arrived, then the final transcript. The base handlers push them
        # with no direction, so they flow downstream to the frames'
        # consumers — a pipeline's STT output is its LLM's input.
        interim = [f.text for f in down if isinstance(f, InterimTranscriptionFrame)]
        final = [f.text for f in down if isinstance(f, TranscriptionFrame)]
        assert interim == ["Hello", " there"]
        assert final == ["Hello there"]

        # A clean run surfaces no error upstream.
        assert not any(isinstance(f, ErrorFrame) for f in up)

    async def test_multi_utterance_speech_yields_a_final_for_every_utterance(self, realtime_server):
        # Finals are commit-driven: every utterance must close at a
        # boundary to keep its transcript. Speech A closes at its VAD
        # stop, speech B at its own — the pauses a pipeline's local VAD
        # detects — so multi-utterance audio keeps every segment.
        audio_a = bytes(range(256)) * 8
        audio_b = bytes(range(128)) * 16
        realtime_server.utterances = [
            (["Hello", " there"], "Hello there"),
            (["Can you", " hear me"], "Can you hear me"),
        ]
        service = UrunSTTService(
            api_key=realtime_server.api_key,
            base_url=realtime_server.url,
            reconnect_backoff_min_wait=0.05,
            reconnect_backoff_max_wait=0.1,
        )

        down, up = await run_test(
            service,
            frames_to_send=[
                InputAudioRawFrame(audio=audio_a, sample_rate=24000, num_channels=1),
                VADUserStoppedSpeakingFrame(),
                InputAudioRawFrame(audio=audio_b, sample_rate=24000, num_channels=1),
                VADUserStoppedSpeakingFrame(),
                # A beat for the second turn's reply events to reach the
                # receive loop before EndFrame tears the pipeline down.
                SleepFrame(sleep=0.5),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
            send_end_frame=True,
            start_timeout=5.0,
        )

        assert realtime_server.appended_audio == [audio_a, audio_b]
        # Two boundaries, two commits; nothing was left uncommitted, so
        # the input-end safety-net commit stays quiet.
        assert realtime_server.commits == 2
        interim = [f.text for f in down if isinstance(f, InterimTranscriptionFrame)]
        final = [f.text for f in down if isinstance(f, TranscriptionFrame)]
        assert interim == ["Hello", " there", "Can you", " hear me"]
        assert final == ["Hello there", "Can you hear me"]
        assert not any(isinstance(f, ErrorFrame) for f in up)

    async def test_trailing_speech_is_committed_at_input_end(self, realtime_server, monkeypatch):
        # Utterance A closes at its VAD boundary; utterance B ends only
        # when the input does, so its turn rides the input-end commit.
        # The commit is sent before the teardown (the parent's stop drops
        # sends once it starts), but the final it triggers races the
        # teardown, so the observable here is the server-side commit
        # count: the trailing speech must reach the server as a
        # committed turn, never be silently dropped.
        audio_a = bytes(range(256)) * 8
        audio_b = bytes(range(128)) * 16
        realtime_server.utterances = [
            (["Hello", " there"], "Hello there"),
            (["Bye", " now"], "Bye now"),
        ]
        service = UrunSTTService(
            api_key=realtime_server.api_key,
            base_url=realtime_server.url,
            reconnect_backoff_min_wait=0.05,
            reconnect_backoff_max_wait=0.1,
        )
        errors = _capture_pushed_error_frames(service, monkeypatch)

        down, up = await run_test(
            service,
            frames_to_send=[
                InputAudioRawFrame(audio=audio_a, sample_rate=24000, num_channels=1),
                VADUserStoppedSpeakingFrame(),
                InputAudioRawFrame(audio=audio_b, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.3),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
            send_end_frame=True,
            start_timeout=5.0,
        )

        # The server saw both turns: the VAD boundary commit and the
        # input-end commit for the trailing speech. The server records in
        # its own coroutine, which can land after the teardown.
        await _wait_until(lambda: realtime_server.commits == 2)
        assert realtime_server.commits == 2
        # Final A was observed in the live pipeline; final B races the
        # teardown, so either outcome is a pass — it surfaced before the
        # connection closed, or it did not.
        finals = [f.text for f in down if isinstance(f, TranscriptionFrame)]
        assert finals in (["Hello there"], ["Hello there", "Bye now"])
        assert not any(isinstance(f, ErrorFrame) for f in up)
        # The input-end commit closed the turn cleanly: the push path
        # that carries drain failures stays empty on success.
        assert errors == []

    async def test_bad_key_refused_at_upgrade_surfaces_error_frame(self, realtime_server):
        service = UrunSTTService(
            api_key="urun_sk_wrong",
            base_url=realtime_server.url,
            reconnect_on_error=False,
        )

        down, up = await run_test(
            service,
            frames_to_send=[SleepFrame(sleep=0.1)],
            send_end_frame=True,
            start_timeout=5.0,
        )

        errors = [f for f in up if isinstance(f, ErrorFrame)]
        assert errors, "the 401 refusal must surface as an ErrorFrame, never silence"
        assert any("401" in (f.error or "") for f in errors)
        assert not any(
            isinstance(f, (InterimTranscriptionFrame, TranscriptionFrame)) for f in (*down, *up)
        )

    async def test_wrong_model_refused_at_upgrade_surfaces_error_frame(self, realtime_server):
        service = UrunSTTService(
            api_key=realtime_server.api_key,
            base_url=realtime_server.url,
            settings=UrunSTTService.Settings(model="nemotron-9.9-asr:fp16"),
            reconnect_on_error=False,
        )

        down, up = await run_test(
            service,
            frames_to_send=[SleepFrame(sleep=0.1)],
            send_end_frame=True,
            start_timeout=5.0,
        )

        errors = [f for f in up if isinstance(f, ErrorFrame)]
        assert errors, "the unknown-model refusal must surface as an ErrorFrame, never silence"
        assert any("404" in (f.error or "") for f in errors)
        assert not any(
            isinstance(f, (InterimTranscriptionFrame, TranscriptionFrame)) for f in (*down, *up)
        )

    async def test_dead_session_at_input_end_surfaces_error_frame(
        self, realtime_server, monkeypatch
    ):
        # A session that never configures holds every append back; past
        # the input-end drain window the held-back speech is dropped,
        # loudly. The raise out of stop only reaches a direct caller —
        # pipelines log and drop it — so the drop must also surface as
        # an ErrorFrame the pipeline observes before the teardown, while
        # the pipeline still tears down normally.
        monkeypatch.setattr("urun_pipecat.stt._INPUT_END_DRAIN_TIMEOUT", 0.2)
        realtime_server.stall_session_updated = True
        audio = bytes(range(256)) * 4
        service = UrunSTTService(
            api_key=realtime_server.api_key,
            base_url=realtime_server.url,
        )
        errors = _capture_pushed_error_frames(service, monkeypatch)

        down, up = await run_test(
            service,
            frames_to_send=[
                InputAudioRawFrame(audio=audio, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.1),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
            send_end_frame=True,
            start_timeout=5.0,
        )

        # The session took the update but never configured, the speech
        # never reached the server, and the drop was announced — never
        # silence — through the frame the pipeline observes.
        assert realtime_server.session_updates, "the stalled session still took the update"
        assert realtime_server.appended_audio == []
        assert realtime_server.commits == 0
        assert errors, "the drain failure must surface as an ErrorFrame, never silence"
        assert any("did not become ready" in (f.error or "") for f in errors)
        assert not any(
            isinstance(f, (InterimTranscriptionFrame, TranscriptionFrame)) for f in (*down, *up)
        )


class TestHubWireRules:
    """The fake server's encoding of the hosted session's rules.

    The service's end-to-end tests rely on the fake refusing what the
    hosted session refuses; these pin the refusals with a raw client on
    the same wire, so the fake cannot silently soften and leave a
    package regression undetected.
    """

    async def test_session_update_naming_a_model_is_refused(self, realtime_server):
        async with websocket_connect(
            _bound_uri(realtime_server),
            additional_headers={"Authorization": f"Bearer {realtime_server.api_key}"},
        ) as websocket:
            await websocket.recv()  # session.created

            await websocket.send(
                json.dumps(
                    {
                        "type": "session.update",
                        "session": {
                            "type": "transcription",
                            "audio": {
                                "input": {"transcription": {"model": DEFAULT_URUN_STT_MODEL}}
                            },
                        },
                    }
                )
            )
            reply = json.loads(await asyncio.wait_for(websocket.recv(), 1.0))

        assert reply["type"] == "error"
        assert reply["code"] == "unsupported_field"
        assert reply["param"] == "input_audio_transcription.model"
        assert realtime_server.session_updates == []

    async def test_append_before_session_update_locks_the_session(self, realtime_server):
        async with websocket_connect(
            _bound_uri(realtime_server),
            additional_headers={"Authorization": f"Bearer {realtime_server.api_key}"},
        ) as websocket:
            await websocket.recv()  # session.created

            await websocket.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(b"a").decode(),
                    }
                )
            )
            await websocket.send(
                json.dumps(
                    {
                        "type": "session.update",
                        "session": {
                            "type": "transcription",
                            "audio": {"input": {"transcription": {"language": "en"}}},
                        },
                    }
                )
            )
            reply = json.loads(await asyncio.wait_for(websocket.recv(), 1.0))

        assert reply["type"] == "error"
        assert reply["code"] == "unsupported_field"
        assert reply["param"] == "session.type"
        assert realtime_server.session_updates == []

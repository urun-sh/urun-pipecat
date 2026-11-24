#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for UrunSTTService.

Construction defaults and loud failures, the model-on-URL WebSocket
override (read from current settings at connect time), the
``session.update`` shape, and the parent event handlers driving
interim/final transcript frames over a recorded event sequence.

``TestEndToEndConsumer`` drives the service against a real local
``websockets`` server speaking uRun's realtime transcription wire: the
upgrade's auth and model refusals, the over-the-wire session
configuration, appended audio, the local-VAD commit, and the reply
events surfacing as Pipecat frames.
"""

import base64
import json
from urllib.parse import parse_qs, urlparse

import pytest
from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.websocket_service import WebsocketService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from websockets.asyncio.server import serve as websocket_serve
from websockets.datastructures import Headers
from websockets.http11 import Response

from urun_pipecat import (
    DEFAULT_URUN_STT_MODEL,
    URUN_REALTIME_URL,
    UrunSTTService,
)

PARENT_URI = f"{URUN_REALTIME_URL}?intent=transcription"
"""The URI the parent's ``_connect_websocket`` builds from ``_base_url``."""


async def _connect_via_override(service: UrunSTTService, monkeypatch) -> tuple:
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
        uri=PARENT_URI,
        additional_headers={"Authorization": "Bearer urun_sk_x"},
    )
    ((uri, kwargs),) = calls
    return uri, kwargs


async def _session_update_audio_input(service: UrunSTTService, monkeypatch) -> dict:
    """Trigger ``session.created`` and return the session.update's audio.input."""
    sent: list[dict] = []

    async def capture_ws_send(message):
        sent.append(message)

    monkeypatch.setattr(service, "_ws_send", capture_ws_send)
    await service._handle_session_created({"type": "session.created"})
    (message,) = sent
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
        assert audio_input["transcription"]["model"] == DEFAULT_URUN_STT_MODEL
        assert audio_input["transcription"]["language"] == "en"
        assert audio_input["transcription"]["prompt"] == "focus on product names"

        model_only = UrunSTTService(
            api_key="urun_sk_x",
            settings=UrunSTTService.Settings(model="x:y"),
        )
        audio_input = await _session_update_audio_input(model_only, monkeypatch)
        assert audio_input["transcription"]["model"] == "x:y"
        assert audio_input["transcription"]["language"] == "en"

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

        assert uri == f"{PARENT_URI}&model=nemotron-3.5-asr%3Afp16"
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
    def _fake_active_session(service: UrunSTTService, monkeypatch) -> tuple[list, list]:
        """Pretend the service is connected with a ready, model-bound session.

        Captures what ``_ws_send`` puts on the open socket and records the
        ``_disconnect``/``_connect`` sequence, returning both lists.
        """
        service._websocket = object()
        service._session_ready = True

        sent: list[dict] = []
        reconnects: list[str] = []

        async def capture_ws_send(message):
            sent.append(message)

        async def fake_disconnect():
            reconnects.append("disconnect")

        async def fake_connect():
            reconnects.append("connect")

        monkeypatch.setattr(service, "_ws_send", capture_ws_send)
        monkeypatch.setattr(service, "_disconnect", fake_disconnect)
        monkeypatch.setattr(service, "_connect", fake_connect)
        return sent, reconnects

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
    async def test_session_update_matches_transcription_session(self, monkeypatch):
        service = UrunSTTService(api_key="urun_sk_x")

        sent: list[dict] = []

        async def capture_ws_send(message):
            sent.append(message)

        monkeypatch.setattr(service, "_ws_send", capture_ws_send)
        await service._handle_session_created({"type": "session.created"})

        message = sent[0]
        assert message["type"] == "session.update"
        assert message["session"]["type"] == "transcription"
        audio_input = message["session"]["audio"]["input"]
        assert audio_input["format"] == {"type": "audio/pcm", "rate": 24000}
        assert audio_input["transcription"]["model"] == DEFAULT_URUN_STT_MODEL
        assert audio_input["transcription"]["language"] == "en"
        assert audio_input["turn_detection"] is None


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
    one answers 404 — the refusals a consumer must observe, never silence. A
    session that upgrades is driven end to end: ``session.created`` on
    connect, ``session.updated`` in answer to the service's
    ``session.update``, appended audio recorded, and on
    ``input_audio_buffer.commit`` the scripted deltas plus the completed
    transcript stream back.
    """

    def __init__(self, *, model: str, api_key: str) -> None:
        self.model = model
        self.api_key = api_key
        self.upgrades: list[dict] = []
        self.session_updates: list[dict] = []
        self.appended_audio: list[bytes] = []
        self.commits = 0
        self.deltas = ["Hello", " there"]
        self.final_text = "Hello there"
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
        return None

    async def _session(self, websocket) -> None:
        await websocket.send(json.dumps({"type": "session.created", "session": {}}))
        async for raw in websocket:
            event = json.loads(raw)
            kind = event.get("type")
            if kind == "session.update":
                self.session_updates.append(event)
                await websocket.send(json.dumps({"type": "session.updated"}))
            elif kind == "input_audio_buffer.append":
                self.appended_audio.append(base64.b64decode(event["audio"]))
            elif kind == "input_audio_buffer.commit":
                self.commits += 1
                for delta in self.deltas:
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
                            "transcript": self.final_text,
                        }
                    )
                )


@pytest.fixture
async def realtime_server():
    """uRun's realtime transcription lane, as a real local WebSocket server."""
    server = await FakeUrunRealtimeServer(
        model=DEFAULT_URUN_STT_MODEL, api_key="urun_sk_e2e"
    ).start()
    yield server
    await server.close()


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
        assert audio_input["transcription"]["model"] == DEFAULT_URUN_STT_MODEL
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

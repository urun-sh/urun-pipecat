#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for UrunRealtimeVoiceService.

``TestConstruction`` pins the loud construction-time failures and the
defaults; ``TestAdapter`` pins the event adapter in isolation — the alias
rewrite, the unmodeled-event drop, and the floor's response-shape fill.
``TestWire`` drives the service end to end through a real pipeline and a
real local WebSocket server speaking uRun's voice-agent wire, so a contract
change on either side of the wire fails here rather than in a customer's
pipeline.
"""

import asyncio
import base64
import json
import struct
from urllib.parse import parse_qs, urlparse

import pytest
from loguru import logger
from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSTextFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.tests.utils import SleepFrame, run_test
from websockets.asyncio.server import serve as websocket_serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK
from websockets.frames import Close
from websockets.http11 import Response

from urun_pipecat import (
    DEFAULT_URUN_VOICE_MODEL,
    URUN_REALTIME_URL,
    TranscriptPreviewResult,
    UrunRealtimeVoiceService,
)
from urun_pipecat.voice import (
    _RESPONSE_REQUIRES_FULL_SHAPE,
    _downmix_to_mono,
    _fill_response_shape,
    _ServerEventAdapter,
)

TEST_KEY = "urun_sk_test"

# A 40 ms chunk of mono PCM16 at 24 kHz — the session's input rate, so the
# pipeline sends it verbatim on both supported Pipecat versions.
AUDIO_CHUNK = bytes(range(256)) * 4
SILENCE_CHUNK = b"\x00\x00" * 192

# A scripted agent turn: a distinct audio byte pattern so the played output
# can be attributed, and a transcript in two deltas.
TURN_AUDIO = bytes([255, 128, 0, 127]) * 12
TURN_TEXT_DELTAS = ["Hello", " there"]
TURN_TEXT = "".join(TURN_TEXT_DELTAS)

# A scripted user turn's input transcription, as the endpoint emits it when
# the session's input transcription is configured: interim deltas while the
# user speaks, then the completed transcript.
INPUT_TEXT = "What is two plus three?"

# The endpoint's typed expiry of a queued dial, as it is sent: no ``event_id``.
QUEUE_TIMEOUT_EVENT = json.dumps(
    {
        "type": "error",
        "error": {
            "type": "server_error",
            "code": "queue_timeout",
            "message": "This model is in high demand, please retry in a few seconds",
        },
    }
)


async def _wait_until(predicate, tries: int = 20, delay: float = 0.05) -> None:
    """Give the server's coroutine a beat to record what it received.

    The server records events in its own task; assertions about them run
    in the test's, which can land first after a teardown.
    """
    for _ in range(tries):
        if predicate():
            return
        await asyncio.sleep(delay)


@pytest.fixture
async def voice_server():
    """uRun's voice-agent realtime session, as a real local WebSocket server."""
    server = await FakeUrunVoiceServer(model=DEFAULT_URUN_VOICE_MODEL, api_key=TEST_KEY).start()
    yield server
    await server.close()


class FakeUrunVoiceServer:
    """A real local WebSocket server speaking uRun's voice-agent wire.

    The front door refuses before the upgrade completes: a bearer key other
    than the bound one answers 401, a model other than the bound one answers
    404 — the refusals a consumer must observe, never silence. A session that
    upgrades is driven end to end, under the rules the hosted session keeps:

    - ``session.created`` on connect; a ``session.update`` that names a model
      is refused with a typed error and no ``session.updated`` — the session
      is already bound to the model on its connect URL.
    - ``input_audio_buffer.append`` accepted continuously, silence included;
      the first append starts the scripted agent turn.
    - The turn streams the server VAD events, the output audio deltas (the
      legacy alias when ``legacy_alias`` is set), the output audio transcript
      deltas, and ``response.done`` with usage.
    - When a ``session.update`` configured input transcription (the GA
      ``session.audio.input.transcription`` object), the turn also streams
      the user turn's input transcription: interim deltas, then a
      ``conversation.item.input_audio_transcription.completed`` — twice for
      ``input_transcript_mode = "final_twice"`` — shaped by
      ``input_transcript_mode``. Without the config the endpoint transcribes
      nothing, so no such event is sent. An update whose transcription names
      a model other than the bound one is refused with a typed error and no
      ``session.updated`` — the endpoint transcribes with the model the
      session was dialed with.
    - An unmodeled event before the turn when ``inject_unknown`` is set —
      one a consumer must survive.
    - A typed error event before the turn when ``pending_error`` is set.
    - The connection closes after the turn when ``close_after_turn`` is set,
      like a session the server ended.
    - ``turns``, when set, scripts several turns instead of the single
      default one: a turn is emitted on the first loud append, and again
      when a loud append follows ``turn_gap`` or more silent appends since
      the previous turn ended — the server-VAD cadence a two-turn session
      has. Every chunk a turn sends is listed in ``turns[i]["chunks"]``
      (sent verbatim, each as its own ``output_audio.delta``) so a test can
      give every chunk unique content and prove it is played exactly once;
      ``turns[i]["done_delay"]`` holds ``response.done`` back after the
      audio. ``response_creates`` and ``turns_emitted`` count what the
      client asked for and what the server generated, so a test can prove
      no unsolicited extra generation happened.
    """

    def __init__(self, *, model: str, api_key: str) -> None:
        self.model = model
        self.api_key = api_key
        self.upgrades: list[dict] = []
        self.session_updates: list[dict] = []
        self.appended_audio: list[bytes] = []
        self.legacy_alias = False
        self.inject_unknown = False
        self.pending_error: dict | None = None
        self.close_after_turn = False
        self.transcript_mode = "deltas"
        self.admission: dict | None = None
        self.turns: list[dict] | None = None
        self.turn_gap = 3
        self.turns_emitted = 0
        self.response_creates = 0
        # The voice-agent's turn posture: when ``owns_turns`` is set the
        # endpoint creates every response itself, refuses a client
        # ``response.create`` with ``duplex_engine_owns_turns`` and answers a
        # ``conversation.item.truncate`` with ``item_not_found`` — both
        # non-fatal, the session keeps serving. ``owns_turns_reported``
        # controls whether ``session.created`` reports the posture
        # (``turn_detection.create_response``), as the hosted endpoint does.
        self.owns_turns = False
        self.owns_turns_reported = True
        self.truncates = 0
        self.closed = False
        # Every ``conversation.item.create`` the client sent, verbatim, and
        # the tool calls the fake is waiting on: call id to the audio chunks
        # of the reply it speaks once the call's output arrives.
        self.items_created: list[dict] = []
        self.open_calls: dict[str, list[bytes]] = {}
        # Input transcription, as the client configured it: ``transcription``
        # is None until a session.update arrives, then the
        # ``session.audio.input.transcription`` object it carried verbatim
        # (``{}`` when the client enabled transcription without naming a
        # model); ``transcription_configured`` is that presence as a bool.
        # Turns emit the user's input transcription only once it is True.
        self.transcription_config: dict | None = None
        self.transcription_configured: bool | None = None
        # How the input transcription is delivered: interim deltas then the
        # final (the common shape), a final with no deltas, a repeated final
        # (what a duplicate must not double), deltas with no final (a turn
        # the endpoint never completed), or nothing.
        self.input_transcript_mode = "deltas_then_final"
        # Every input transcription event the fake has sent, so a test can
        # prove the endpoint transcribed nothing.
        self.input_transcription_events = 0
        # The display-preview opt-in: every ``urun.transcript_preview``
        # client event the session sent (recorded even when unsupported),
        # whether the fake speaks the feature at all, the scripted preview
        # revisions a turn emits once a session opted in, and one straggler
        # event sent AFTER the turn's completed transcript. A scripted turn
        # carries its revisions in ``turns[i]["previews"]`` instead.
        self.preview_opt_ins: list[dict] = []
        self.supports_preview = True
        self.preview_enabled = False
        self.preview_script: list[dict] | None = None
        self.preview_straggler: dict | None = None
        self.preview_events_sent = 0
        self._server = None
        self._connections = []
        self._silent_streak = 0

    async def start(self) -> "FakeUrunVoiceServer":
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
            self._server.close()
            await self._server.wait_closed()

    async def _admit(self, connection, request) -> Response | None:
        """The front door: record the upgrade attempt, refuse the bad ones."""
        query = {key: value[0] for key, value in parse_qs(urlparse(request.path).query).items()}
        auth = request.headers.get("Authorization")
        self.upgrades.append({"auth": auth, "model": query.get("model")})
        if auth != f"Bearer {self.api_key}":
            return Response(401, "Unauthorized", Headers(), b"{}")
        if query.get("model") != self.model:
            return Response(404, "Not Found", Headers(), b"{}")
        return None

    async def _session(self, websocket) -> None:
        self._connections.append(websocket)
        try:
            if self.admission is not None:
                # A dial the endpoint holds in its capacity queue: the
                # admission status is the only traffic until a seat opens.
                await websocket.send(json.dumps(self.admission))
            session_obj = {"id": "sess", "model": self.model}
            if self.owns_turns and self.owns_turns_reported:
                session_obj["turn_detection"] = {
                    "type": "server_vad",
                    "silence_duration_ms": 500,
                    "create_response": True,
                    "interrupt_response": True,
                }
            await websocket.send(
                json.dumps(
                    {
                        "type": "session.created",
                        "event_id": "srv_session_created",
                        "session": session_obj,
                    }
                )
            )
            async for raw in websocket:
                event = json.loads(raw)
                kind = event.get("type")
                if kind == "session.update":
                    session = event.get("session") or {}
                    if "model" in session:
                        await self._refuse_update(
                            websocket,
                            "session.model",
                            "the session is bound to its model at upgrade time; a session.update "
                            "must not name one",
                        )
                    else:
                        audio = session.get("audio") or {}
                        transcription = (audio.get("input") or {}).get("transcription")
                        if (
                            isinstance(transcription, dict)
                            and "model" in transcription
                            and transcription["model"] != self.model
                        ):
                            # The session transcribes with the model it was
                            # bound to at upgrade time: an update naming a
                            # different transcription model is refused, never
                            # silently honored — what production does with the
                            # config a consumer must not send.
                            await self._refuse_update(
                                websocket,
                                "input_audio_transcription.model",
                                f"\"{transcription['model']}\" doesn't match bound "
                                f"model {self.model}",
                            )
                            continue
                        self.session_updates.append(event)
                        self.transcription_config = transcription
                        self.transcription_configured = transcription is not None
                        await websocket.send(
                            json.dumps(
                                {
                                    "type": "session.updated",
                                    "event_id": "srv_session_updated",
                                    "session": session,
                                }
                            )
                        )
                elif kind == "input_audio_buffer.append":
                    audio = base64.b64decode(event["audio"])
                    self.appended_audio.append(audio)
                    await self._emit_turn(websocket, audio)
                elif kind == "urun.transcript_preview":
                    # The display-preview opt-in, recorded whenever it
                    # arrives. A fake that speaks the feature flips the
                    # flag; one that predates the feature answers
                    # unknown_event, like the older adapter does.
                    self.preview_opt_ins.append(event)
                    if self.supports_preview:
                        self.preview_enabled = event.get("enabled") is True
                    else:
                        await websocket.send(
                            json.dumps(
                                {
                                    "type": "error",
                                    "event_id": "srv_preview_unknown_event",
                                    "error": {
                                        "type": "invalid_request_error",
                                        "code": "unknown_event",
                                        "message": (
                                            f"event type {kind} is not supported by this adapter"
                                        ),
                                        "param": None,
                                    },
                                }
                            )
                        )
                elif kind == "response.create":
                    # The client asked for a generation itself. The example
                    # never does during a turn; a test asserts that.
                    self.response_creates += 1
                    if self.owns_turns:
                        await self._refuse(
                            websocket,
                            "duplex_engine_owns_turns",
                            "this model is a full-duplex speech engine that decides its own "
                            "turns; response.create is not accepted",
                            "response.create",
                        )
                elif kind == "conversation.item.truncate":
                    self.truncates += 1
                    if self.owns_turns:
                        await self._refuse(
                            websocket,
                            "item_not_found",
                            f"no assistant message item with id {json.dumps(event.get('item_id'))}",
                            "item_id",
                        )
                elif kind == "conversation.item.create":
                    item = event.get("item") or {}
                    self.items_created.append(item)
                    call_id = item.get("call_id")
                    if item.get("type") == "function_call_output" and call_id in self.open_calls:
                        await self._emit_tool_reply(
                            websocket, call_id, self.open_calls.pop(call_id)
                        )
        finally:
            # The handler ends only when the client disconnects or the
            # server closed the socket itself.
            self.closed = True

    async def _emit_turn(self, websocket, audio: bytes | None = None) -> None:
        """Emit one scripted agent turn: server VAD, audio, transcript, done."""
        if self.turns is not None:
            # Scripted multi-turn cadence: a turn fires on the first loud
            # append, and again once a loud append follows enough silence
            # after the previous turn. Silence never triggers a turn.
            loud = any(sample != 0 for sample in memoryview(audio).cast("h"))
            if not loud:
                self._silent_streak += 1
                return
            if self.turns_emitted > 0 and self._silent_streak < self.turn_gap:
                return
            self._silent_streak = 0
            if self.turns_emitted >= len(self.turns):
                return
            spec = self.turns[self.turns_emitted]
            self.turns_emitted += 1
            await self._emit_scripted_turn(websocket, spec)
            return
        if self.inject_unknown:
            # An event Pipecat has no model for and the adapter does not handle.
            await websocket.send(json.dumps({"type": "urun.unmodeled", "event_id": "srv_unknown"}))
        if self.pending_error is not None:
            await websocket.send(json.dumps(self.pending_error))
            self.pending_error = None
            return
        item_id = "item1"
        response_id = "resp1"
        await websocket.send(
            json.dumps(
                {
                    "type": "input_audio_buffer.speech_started",
                    "event_id": "srv_speech_started",
                    "audio_start_ms": 0,
                    "item_id": item_id,
                }
            )
        )
        await self._emit_previews(websocket, item_id, self.preview_script)
        await self._emit_input_deltas(websocket, item_id)
        await websocket.send(
            json.dumps(
                {
                    "type": "input_audio_buffer.speech_stopped",
                    "event_id": "srv_speech_stopped",
                    "audio_end_ms": 200,
                    "item_id": item_id,
                }
            )
        )
        await self._emit_input_final(websocket, item_id)
        await websocket.send(
            json.dumps(
                {
                    "type": "response.created",
                    "event_id": "srv_response_created",
                    "response": {"id": response_id},
                }
            )
        )
        audio_type = "response.audio.delta" if self.legacy_alias else "response.output_audio.delta"
        await websocket.send(
            json.dumps(
                {
                    "type": audio_type,
                    "event_id": "srv_audio_delta",
                    "response_id": response_id,
                    "item_id": item_id,
                    "output_index": 0,
                    "content_index": 0,
                    "delta": base64.b64encode(TURN_AUDIO).decode(),
                }
            )
        )
        # The transcript's wire shape: streamed deltas (the common case),
        # a done-only transcript carrying the whole text at once (a
        # done-only server), deltas followed by a done that repeats them
        # (which must never double the text), or a done with nothing in it
        # (the audio-only case).
        mode = self.transcript_mode
        if mode in ("deltas", "delta_plus_done"):
            for index, delta in enumerate(TURN_TEXT_DELTAS):
                await websocket.send(
                    json.dumps(
                        {
                            "type": "response.output_audio_transcript.delta",
                            "event_id": f"srv_transcript_delta_{index}",
                            "response_id": response_id,
                            "item_id": item_id,
                            "output_index": 0,
                            "content_index": 0,
                            "delta": delta,
                        }
                    )
                )
                # The endpoint streams the same text on a second lane, the
                # one OpenAI's text-only modality uses; production traces
                # show both arriving for every audio reply.
                await websocket.send(
                    json.dumps(
                        {
                            "type": "response.output_text.delta",
                            "event_id": f"srv_text_delta_{index}",
                            "response_id": response_id,
                            "item_id": item_id,
                            "output_index": 0,
                            "content_index": 0,
                            "delta": delta,
                        }
                    )
                )
        if mode in ("done_only", "delta_plus_done", "done_empty"):
            await websocket.send(
                json.dumps(
                    {
                        "type": "response.output_audio_transcript.done",
                        "event_id": "srv_transcript_done",
                        "response_id": response_id,
                        "item_id": item_id,
                        "output_index": 0,
                        "content_index": 0,
                        "transcript": "" if mode == "done_empty" else TURN_TEXT,
                    }
                )
            )
        await websocket.send(
            json.dumps(
                {
                    "type": "response.done",
                    "event_id": "srv_response_done",
                    "response": {
                        "id": response_id,
                        "object": "realtime.response",
                        "status": "completed",
                        "status_details": None,
                        "output": [],
                        "usage": {
                            "input_tokens": 12,
                            "output_tokens": 7,
                            "total_tokens": 19,
                            "input_token_details": {},
                            "output_token_details": {},
                        },
                    },
                }
            )
        )
        if self.close_after_turn:
            await websocket.close()

    async def _emit_scripted_turn(self, websocket, spec: dict) -> None:
        """Emit one turn from a ``turns`` spec: unique chunks, timed done.

        ``spec``: ``chunks`` (list of bytes, each sent as its own
        ``output_audio.delta``, in order), ``chunk_delay`` seconds between
        deltas (default 0), ``done_delay`` seconds to hold
        ``response.done`` after the last delta (default 0), ``transcript``
        (str, streamed as transcript deltas; ``None`` sends no transcript
        events — the audio-only shape).
        """
        item_id = f"item{self.turns_emitted}"
        response_id = f"resp{self.turns_emitted}"
        await websocket.send(
            json.dumps(
                {
                    "type": "input_audio_buffer.speech_started",
                    "event_id": f"srv_speech_started_{item_id}",
                    "audio_start_ms": 0,
                    "item_id": item_id,
                }
            )
        )
        await self._emit_previews(websocket, item_id, spec.get("previews"))
        await self._emit_input_deltas(websocket, item_id, text=spec.get("input_transcript"))
        await websocket.send(
            json.dumps(
                {
                    "type": "input_audio_buffer.speech_stopped",
                    "event_id": f"srv_speech_stopped_{item_id}",
                    "audio_end_ms": 200,
                    "item_id": item_id,
                }
            )
        )
        if spec.get("user_item"):
            # The hosted endpoint adds the user's utterance to its
            # conversation as an item once the turn is committed.
            await websocket.send(
                json.dumps(
                    {
                        "type": "conversation.item.added",
                        "event_id": f"srv_item_added_{item_id}",
                        "previous_item_id": None,
                        "item": {
                            "id": item_id,
                            "object": "realtime.item",
                            "type": "message",
                            "role": "user",
                            "status": "completed",
                            "content": [{"type": "input_audio", "transcript": INPUT_TEXT}],
                        },
                    }
                )
            )
        await self._emit_input_final(websocket, item_id, text=spec.get("input_transcript"))
        await websocket.send(
            json.dumps(
                {
                    "type": "response.created",
                    "event_id": f"srv_response_created_{item_id}",
                    "response": {"id": response_id},
                }
            )
        )
        if spec.get("function_call"):
            await self._emit_function_call(websocket, response_id, spec)
            return
        audio_type = "response.audio.delta" if self.legacy_alias else "response.output_audio.delta"
        for index, chunk in enumerate(spec.get("chunks", [])):
            if index and spec.get("chunk_delay"):
                await asyncio.sleep(spec["chunk_delay"])
            await websocket.send(
                json.dumps(
                    {
                        "type": audio_type,
                        "event_id": f"srv_audio_delta_{item_id}_{index}",
                        "response_id": response_id,
                        "item_id": item_id,
                        "output_index": 0,
                        "content_index": 0,
                        "delta": base64.b64encode(chunk).decode(),
                    }
                )
            )
        transcript = spec.get("transcript")
        if transcript:
            await websocket.send(
                json.dumps(
                    {
                        "type": "response.output_audio_transcript.delta",
                        "event_id": f"srv_transcript_delta_{item_id}",
                        "response_id": response_id,
                        "item_id": item_id,
                        "output_index": 0,
                        "content_index": 0,
                        "delta": transcript,
                    }
                )
            )
        if spec.get("done_delay"):
            await asyncio.sleep(spec["done_delay"])
        await websocket.send(
            json.dumps(
                {
                    "type": "response.done",
                    "event_id": f"srv_response_done_{item_id}",
                    "response": {
                        "id": response_id,
                        "object": "realtime.response",
                        "status": "completed",
                        "status_details": None,
                        "output": [],
                        "usage": {
                            "input_tokens": 12,
                            "output_tokens": 7,
                            "total_tokens": 19,
                            "input_token_details": {},
                            "output_token_details": {},
                        },
                    },
                }
            )
        )

    async def _emit_function_call(self, websocket, response_id: str, spec: dict) -> None:
        """Answer a turn with a tool call, as the hosted endpoint does.

        ``spec["function_call"]``: ``name``, ``call_id`` and ``arguments``
        (a JSON string). The response carries only the call: the endpoint
        adds the call item to its conversation, streams its arguments and
        ends the response. Its spoken answer comes once the client returns
        the call's ``function_call_output`` (see :meth:`_emit_tool_reply`):
        ``spec["after_tool"]`` holds that reply's audio chunks.
        """
        call = spec["function_call"]
        # The hosted endpoint takes a beat after the committed utterance to
        # produce the call (about 130 ms in a production trace), so the
        # user's turn has settled in the pipeline by the time it arrives.
        await asyncio.sleep(0.15)
        item = {
            "id": f"{response_id}_call",
            "object": "realtime.item",
            "type": "function_call",
            "status": "in_progress",
            "name": call["name"],
            "call_id": call["call_id"],
            "arguments": "",
        }
        self.open_calls[call["call_id"]] = spec.get("after_tool", [])
        await websocket.send(
            json.dumps(
                {
                    "type": "conversation.item.added",
                    "event_id": f"srv_item_added_{item['id']}",
                    "previous_item_id": None,
                    "item": item,
                }
            )
        )
        await websocket.send(
            json.dumps(
                {
                    "type": "response.function_call_arguments.done",
                    "event_id": f"srv_args_done_{item['id']}",
                    "response_id": response_id,
                    "item_id": item["id"],
                    "output_index": 0,
                    "call_id": call["call_id"],
                    "name": call["name"],
                    "arguments": call["arguments"],
                }
            )
        )
        await self._send_response_done(websocket, response_id)

    async def _emit_tool_reply(self, websocket, call_id: str, chunks: list[bytes]) -> None:
        """Continue the turn after a tool result, as an endpoint that owns its turns does."""
        response_id = f"resp_after_{call_id}"
        await websocket.send(
            json.dumps(
                {
                    "type": "response.created",
                    "event_id": f"srv_response_created_{response_id}",
                    "response": {"id": response_id},
                }
            )
        )
        for index, chunk in enumerate(chunks):
            await websocket.send(
                json.dumps(
                    {
                        "type": "response.output_audio.delta",
                        "event_id": f"srv_audio_delta_{response_id}_{index}",
                        "response_id": response_id,
                        "item_id": f"{response_id}_msg",
                        "output_index": 0,
                        "content_index": 0,
                        "delta": base64.b64encode(chunk).decode(),
                    }
                )
            )
        await self._send_response_done(websocket, response_id)

    async def _send_response_done(self, websocket, response_id: str) -> None:
        await websocket.send(
            json.dumps(
                {
                    "type": "response.done",
                    "event_id": f"srv_response_done_{response_id}",
                    "response": {
                        "id": response_id,
                        "object": "realtime.response",
                        "status": "completed",
                        "status_details": None,
                        "output": [],
                        "usage": {
                            "input_tokens": 12,
                            "output_tokens": 7,
                            "total_tokens": 19,
                            "input_token_details": {},
                            "output_token_details": {},
                        },
                    },
                }
            )
        )

    async def _emit_previews(self, websocket, item_id: str, script) -> None:
        """Emit one user turn's scripted interim transcripts.

        Only when the session opted in. Each step is a replacement
        revision the endpoint streams while the user speaks:
        ``{"start_ms": int, "rev": int, "text": str}`` — the utterance's
        whole hypothesis so far, sent in scripted order (a test scripts a
        stale or repeated revision by listing one).
        """
        if not self.preview_enabled or not script:
            return
        for step in script:
            self.preview_events_sent += 1
            await websocket.send(
                json.dumps(
                    {
                        "type": "urun.transcript_preview",
                        "event_id": f"srv_preview_{item_id}_{step['rev']}",
                        "start_ms": step.get("start_ms", 0),
                        "rev": step["rev"],
                        "text": step["text"],
                    }
                )
            )

    async def _emit_input_deltas(
        self, websocket, item_id: str, text: str | None = None
    ) -> None:
        """Stream one user turn's interim transcription deltas.

        Only when the client configured input transcription, and only in the
        modes that carry deltas. The turn's text is split into three
        fragments — the endpoint's interims are fragments of the turn's
        text, not running totals — unless the turn spec named one.
        """
        if not self.transcription_configured or self.input_transcript_mode not in (
            "deltas_then_final",
            "deltas_no_final",
        ):
            return
        text = INPUT_TEXT if text is None else text
        step = max(1, -(-len(text) // 3))
        for index in range(0, len(text), step):
            self.input_transcription_events += 1
            await websocket.send(
                json.dumps(
                    {
                        "type": "conversation.item.input_audio_transcription.delta",
                        "event_id": f"srv_input_delta_{item_id}_{index}",
                        "item_id": item_id,
                        "content_index": 0,
                        "delta": text[index : index + step],
                    }
                )
            )

    async def _emit_input_final(
        self, websocket, item_id: str, text: str | None = None
    ) -> None:
        """Emit one user turn's completed input transcription.

        Only when the client configured input transcription, and only in the
        modes that carry a final — once for the common shapes, twice for
        ``final_twice`` so a duplicate final has a consumer to meet.
        """
        if not self.transcription_configured or self.input_transcript_mode not in (
            "deltas_then_final",
            "final_only",
            "final_twice",
        ):
            return
        text = INPUT_TEXT if text is None else text
        finals = 2 if self.input_transcript_mode == "final_twice" else 1
        for attempt in range(finals):
            self.input_transcription_events += 1
            await websocket.send(
                json.dumps(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "event_id": f"srv_input_final_{item_id}_{attempt}",
                        "item_id": item_id,
                        "content_index": 0,
                        "transcript": text,
                    }
                )
            )
        if self.preview_straggler is not None and self.preview_enabled:
            # A straggling preview revision for the utterance whose
            # transcript just completed — a replayed event the consumer
            # must not re-open the closed display turn with. Sent only
            # after a completed transcript actually went out.
            self.preview_events_sent += 1
            step = self.preview_straggler
            await websocket.send(
                json.dumps(
                    {
                        "type": "urun.transcript_preview",
                        "event_id": f"srv_preview_straggler_{item_id}",
                        "start_ms": step.get("start_ms", 0),
                        "rev": step["rev"],
                        "text": step["text"],
                    }
                )
            )

    async def _refuse_update(self, websocket, param: str, message: str) -> None:
        error = {
            "type": "error",
            "event_id": "srv_error",
            "error": {"type": "invalid_request_error", "param": param, "message": message},
        }
        await websocket.send(json.dumps(error))

    async def _refuse(self, websocket, code: str, message: str, param: str) -> None:
        """A non-fatal refusal of one client request; the session keeps serving."""
        error = {
            "type": "error",
            "event_id": f"srv_error_{code}",
            "error": {
                "type": "invalid_request_error",
                "code": code,
                "message": message,
                "param": param,
            },
        }
        await websocket.send(json.dumps(error))


class TestConstruction:
    """The loud construction-time failures and the defaults."""

    async def test_missing_api_key_raises_at_construction(self, monkeypatch):
        monkeypatch.delenv("URUN_API_KEY", raising=False)
        with pytest.raises(ValueError, match="api_key"):
            UrunRealtimeVoiceService()

    async def test_api_key_from_env(self, monkeypatch):
        monkeypatch.setenv("URUN_API_KEY", TEST_KEY)
        service = UrunRealtimeVoiceService()
        assert service.api_key == TEST_KEY

    async def test_api_key_argument_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("URUN_API_KEY", "urun_sk_env")
        service = UrunRealtimeVoiceService(api_key=TEST_KEY)
        assert service.api_key == TEST_KEY

    async def test_defaults(self):
        service = UrunRealtimeVoiceService(api_key=TEST_KEY)
        # The model rides the connect URL: the parent appends it as a query
        # parameter, so the endpoint binds the session to it at upgrade time.
        assert service.base_url == f"{URUN_REALTIME_URL}?model={DEFAULT_URUN_VOICE_MODEL}"
        assert service._settings.model == DEFAULT_URUN_VOICE_MODEL

    async def test_model_argument_wins(self):
        service = UrunRealtimeVoiceService(api_key=TEST_KEY, model="other-voice-agent")
        assert service._settings.model == "other-voice-agent"

    async def test_blank_model_raises_at_construction(self):
        with pytest.raises(ValueError, match="model"):
            UrunRealtimeVoiceService(api_key=TEST_KEY, model="  ")

    async def test_settings_delta_cures_a_blank_model_argument(self):
        # The resolved model is what connects: the ``model`` argument
        # overlaid with the settings delta, and the delta wins. A blank
        # argument under a valid delta resolves to the delta's model —
        # only a blank resolved model raises.
        service = UrunRealtimeVoiceService(
            api_key=TEST_KEY,
            model="  ",
            settings=UrunRealtimeVoiceService.Settings(model="delta-voice-agent"),
        )
        assert service._settings.model == "delta-voice-agent"

    async def test_blank_model_from_settings_raises_at_construction(self):
        with pytest.raises(ValueError, match="model"):
            UrunRealtimeVoiceService(
                api_key=TEST_KEY,
                settings=UrunRealtimeVoiceService.Settings(model="  "),
            )

    async def test_settings_delta_wins(self):
        service = UrunRealtimeVoiceService(
            api_key=TEST_KEY,
            settings=UrunRealtimeVoiceService.Settings(model="delta-voice-agent"),
        )
        assert service._settings.model == "delta-voice-agent"


class TestDownmix:
    """The mono downmix in isolation: what a multichannel frame becomes."""

    def test_mono_audio_is_returned_unchanged(self):
        audio = bytes(range(256))
        assert _downmix_to_mono(audio, 1) is audio

    def test_stereo_frames_are_averaged(self):
        # Each output sample is the average of the frame's channels, so a
        # centered stereo capture keeps its level: (100 + 200) // 2 = 150.
        stereo = struct.pack("<4h", 100, 200, -100, -200)
        assert _downmix_to_mono(stereo, 2) == struct.pack("<2h", 150, -150)

    def test_three_channels_are_averaged(self):
        channels = struct.pack("<3h", 100, 200, 300)
        assert _downmix_to_mono(channels, 3) == struct.pack("<1h", 200)

    def test_an_incomplete_final_frame_is_dropped(self):
        # Three mono samples of a stereo frame: the trailing half-frame has
        # no pair to average, so it is dropped rather than shifted.
        stereo = struct.pack("<3h", 100, 200, -100)
        assert _downmix_to_mono(stereo, 2) == struct.pack("<1h", 150)


class TestAdapter:
    """The event adapter in isolation: what it rewrites, drops, and fills."""

    def _adapt(self, raw: dict) -> dict | None:
        adapter = _ServerEventAdapter(None)
        message = adapter._adapt(json.dumps(raw))
        return json.loads(message) if message is not None else None

    def test_legacy_audio_alias_is_rewritten(self):
        raw = {
            "type": "response.audio.delta",
            "event_id": "e",
            "response_id": "resp",
            "item_id": "item",
            "output_index": 0,
            "content_index": 0,
            "delta": base64.b64encode(TURN_AUDIO).decode(),
        }
        adapted = self._adapt(raw)
        assert adapted["type"] == "response.output_audio.delta"
        assert adapted["delta"] == raw["delta"]

    def test_unmodeled_event_is_dropped(self):
        assert self._adapt({"type": "session.queued", "event_id": "e"}) is None

    # -- server-owned turns ---------------------------------------------------

    def _refusal(self, code: str) -> dict:
        return {
            "type": "error",
            "event_id": "e",
            "error": {"type": "invalid_request_error", "code": code, "message": "m", "param": "p"},
        }

    def test_turn_ownership_reported_from_session_created(self):
        sources = []
        adapter = _ServerEventAdapter(None, on_server_owns_turns=sources.append)
        created = {
            "type": "session.created",
            "event_id": "e",
            "session": {
                "id": "s",
                "turn_detection": {"type": "server_vad", "create_response": True},
            },
        }
        assert adapter._adapt(json.dumps(created)) is not None
        assert sources == ["session"]
        # A session that leaves response creation to the client reports nothing.
        created["session"]["turn_detection"]["create_response"] = False
        adapter._adapt(json.dumps(created))
        created["session"]["turn_detection"] = None
        adapter._adapt(json.dumps(created))
        assert sources == ["session"]

    def test_owns_turns_refusal_is_dropped_and_reported(self):
        sources = []
        adapter = _ServerEventAdapter(None, on_server_owns_turns=sources.append)
        assert adapter._adapt(json.dumps(self._refusal("duplex_engine_owns_turns"))) is None
        assert sources == ["refusal"]

    def test_item_not_found_is_dropped(self):
        assert self._adapt(self._refusal("item_not_found")) is None

    def test_other_errors_still_reach_the_parent(self):
        adapted = self._adapt(self._refusal("insufficient_credits"))
        assert adapted is not None and adapted["error"]["code"] == "insufficient_credits"

    # -- done-only transcripts ----------------------------------------------
    #
    # The wire streams an item's transcript as
    # ``response.output_audio_transcript.delta`` pieces and ends the item with
    # its ``.done``. A done-only server is the fallback: because the parent
    # dispatches only the ``.delta`` event, a done without deltas is rewritten
    # into one; deltas keep their done untouched.

    def _adapter(self):
        return _ServerEventAdapter(None)

    def _done(self, transcript: str, item: str = "item1") -> dict:
        return {
            "type": "response.output_audio_transcript.done",
            "event_id": "srv_done",
            "response_id": "resp1",
            "item_id": item,
            "output_index": 0,
            "content_index": 0,
            "transcript": transcript,
        }

    async def test_done_only_transcript_becomes_one_delta_then_the_done(self):
        adapter = self._adapter()
        delta = json.loads(adapter._adapt(json.dumps(self._done(TURN_TEXT))))
        assert delta["type"] == "response.output_audio_transcript.delta"
        assert delta["item_id"] == "item1"
        assert delta["delta"] == TURN_TEXT
        from pipecat.services.openai.realtime import events

        events.parse_server_event(json.dumps(delta))
        # The original done follows it, in order, out of the queue — the
        # parent still needs the done for the turn-end frames.
        done = json.loads(await adapter.__anext__())
        assert done["type"] == "response.output_audio_transcript.done"
        assert done["transcript"] == TURN_TEXT

    def test_delta_then_done_never_doubles_the_text(self):
        adapter = self._adapter()
        streamed = {
            "type": "response.output_audio_transcript.delta",
            "event_id": "srv_delta",
            "response_id": "resp1",
            "item_id": "item1",
            "output_index": 0,
            "content_index": 0,
            "delta": TURN_TEXT,
        }
        adapter._adapt(json.dumps(streamed))
        done = json.loads(adapter._adapt(json.dumps(self._done(TURN_TEXT))))
        assert done["type"] == "response.output_audio_transcript.done"
        # Nothing was queued ahead of it: the streamed text stands alone.
        assert not adapter._pending

    def test_empty_done_is_passed_through_untouched(self):
        # No text in the done: nothing to synthesize, and a placeholder
        # would be a fabricated transcript. The pipeline shows audio only.
        adapter = self._adapter()
        done = json.loads(adapter._adapt(json.dumps(self._done(""))))
        assert done["type"] == "response.output_audio_transcript.done"
        assert done["transcript"] == ""
        assert not adapter._pending

    def test_a_new_response_forgets_its_predecessor(self):
        # Tracking is per response: one response's done clears the items
        # that streamed, so the next response's done-only item gets its
        # own delta.
        adapter = self._adapter()
        adapter._adapt(json.dumps(self._done(TURN_TEXT, item="item1")))
        assert adapter._transcript_delta_items == {"item1"}
        adapter._adapt(
            json.dumps({"type": "response.done", "event_id": "e", "response": {"id": "r2"}})
        )
        assert adapter._transcript_delta_items == set()
        delta = json.loads(adapter._adapt(json.dumps(self._done(TURN_TEXT, item="item2"))))
        assert delta["delta"] == TURN_TEXT

    def test_session_events_reach_the_callback(self):
        events: list[tuple[str, str | None]] = []
        adapter = _ServerEventAdapter(None, on_session_event=lambda e, r: events.append((e, r)))
        assert adapter._adapt(json.dumps({"type": "session.queued"})) is None
        update = {"type": "session.queued", "position": 2, "waited_ms": 30299}
        assert adapter._adapt(json.dumps(update)) is None
        assert adapter._adapt(json.dumps({"type": "urun.admission", "status": "queued"})) is None
        assert (
            adapter._adapt(
                json.dumps(
                    {
                        "type": "urun.admission",
                        "status": "rejected",
                        "reason": "queue-wait budget expired",
                    }
                )
            )
            is None
        )
        adapted = adapter._adapt(
            json.dumps({"type": "session.updated", "event_id": "e", "session": {"id": "s1"}})
        )
        assert adapted is not None
        assert events == [
            ("queued", None),
            ("queued", "position 2, waited 30s"),
            ("queued", None),
            ("failed", "queue-wait budget expired"),
            ("ready", None),
        ]

    def test_an_expired_queue_wait_reports_failed_and_stays_an_error(self):
        from pipecat.services.openai.realtime import events

        session: list[tuple[str, str | None]] = []
        adapter = _ServerEventAdapter(None, on_session_event=lambda e, r: session.append((e, r)))
        adapted = adapter._adapt(QUEUE_TIMEOUT_EVENT)
        reason = "This model is in high demand, please retry in a few seconds"
        assert session == [("failed", reason)]
        # Still dispatched, so the parent raises its ErrorFrame.
        assert events.parse_server_event(adapted).error.code == "queue_timeout"

    def test_a_raising_session_event_callback_cannot_kill_the_loop(self):
        def boom(event, detail):
            raise RuntimeError("callback bug")

        adapter = _ServerEventAdapter(None, on_session_event=boom)
        assert adapter._adapt(json.dumps({"type": "urun.admission", "status": "queued"})) is None

    def test_unparseable_message_is_dropped(self):
        adapter = _ServerEventAdapter(None)
        assert adapter._adapt("not json") is None

    async def test_normal_close_ends_the_iterator(self):
        # The parent's receive loop iterates the adapter, so a normal close
        # must end iteration the way the raw connection's iterator does —
        # not surface as ConnectionClosedOK, which would log the session's
        # every clean close as an unexpected exception.
        class _ClosedWebsocket:
            async def recv(self):
                raise ConnectionClosedOK(Close(1000, ""), Close(1000, ""), True)

        adapter = _ServerEventAdapter(_ClosedWebsocket())
        with pytest.raises(StopAsyncIteration):
            await adapter.__anext__()

    async def test_abnormal_close_keeps_raising(self):
        class _BrokenWebsocket:
            async def recv(self):
                raise ConnectionClosedError(Close(1006, ""), None, None)

        adapter = _ServerEventAdapter(_BrokenWebsocket())
        with pytest.raises(ConnectionClosedError):
            await adapter.__anext__()

    async def test_admission_status_is_reported_not_dropped_silently(self):
        # The waiting status is the only traffic on a queued dial's socket,
        # so it must be readable in the log rather than vanish among the
        # unmodeled events; the terminal verdict is a warning, since the
        # server closes the socket right after it.
        records = []
        handler_id = logger.add(records.append, level="INFO")
        try:
            assert self._adapt({"type": "urun.admission", "status": "queued"}) is None
            assert (
                self._adapt(
                    {
                        "type": "urun.admission",
                        "status": "rejected",
                        "reason": "queue-wait budget expired",
                    }
                )
                is None
            )
        finally:
            logger.remove(handler_id)
        assert any("session admission: queued" in record for record in records)
        assert any(
            "session admission: rejected (queue-wait budget expired)" in record
            for record in records
        )

    def test_thin_response_is_adapted_to_the_installed_model(self):
        # The current version's Response model has every field defaulted, so
        # the fill never engages and the event passes through untouched; the
        # floor's model requires the fields, so the fill completes them. The
        # event must parse on the installed version either way.
        raw = {
            "type": "response.done",
            "event_id": "e",
            "response": {"id": "resp"},
        }
        adapted = self._adapt(raw)
        from pipecat.services.openai.realtime import events

        events.parse_server_event(json.dumps(adapted))
        if _RESPONSE_REQUIRES_FULL_SHAPE:
            assert adapted["response"]["object"] == "realtime.response"
            assert adapted["response"]["output"] == []
        else:
            assert adapted["response"] == {"id": "resp"}

    def test_floor_shape_fill_completes_a_thin_response(self):
        raw = {
            "type": "response.done",
            "event_id": "e",
            "response": {"id": "resp"},
        }
        assert _fill_response_shape(raw) is True
        filled = raw["response"]
        assert filled["object"] == "realtime.response"
        assert filled["status"] == "completed"
        assert filled["status_details"] is None
        assert filled["output"] == []
        # The parent reads the usage block unguarded, so the fill must
        # complete it with the blocks the floor's model requires — parsed
        # here against the installed model, whichever shape that is.
        from pipecat.services.openai.realtime import events

        events.parse_server_event(json.dumps(raw))

    def test_floor_shape_fill_completes_a_null_usage(self):
        # A present-but-null field is as fatal to the floor as a missing one:
        # a ``usage: null`` parses, then the floor's unguarded usage read
        # crashes on it. The fill must replace it too.
        raw = {
            "type": "response.done",
            "event_id": "e",
            "response": {
                "id": "resp",
                "object": "realtime.response",
                "status": "completed",
                "status_details": None,
                "output": [],
                "usage": None,
            },
        }
        assert _fill_response_shape(raw) is True
        filled = raw["response"]
        assert filled["usage"]["input_tokens"] == 0
        assert filled["usage"]["input_token_details"] == {}
        assert filled["usage"]["output_token_details"] == {}
        from pipecat.services.openai.realtime import events

        events.parse_server_event(json.dumps(raw))

    def test_fill_leaves_a_complete_response_alone(self):
        raw = {
            "type": "response.done",
            "event_id": "e",
            "response": {
                "id": "resp",
                "object": "realtime.response",
                "status": "completed",
                "status_details": None,
                "output": [],
                "usage": {
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "total_tokens": 2,
                    "input_token_details": {},
                    "output_token_details": {},
                },
            },
        }
        assert _fill_response_shape(raw) is False

    def test_floor_shape_fill_completes_a_partial_usage(self):
        # A present-but-partial usage block is as fatal to the floor as a
        # missing one: the floor's ``Usage`` model requires every key, so a
        # ``response.done`` carrying half of one fails to parse and the
        # turn-end signal is lost. The fill must keep the server's counts
        # and add only the missing keys.
        raw = {
            "type": "response.done",
            "event_id": "e",
            "response": {
                "id": "resp",
                "object": "realtime.response",
                "status": "completed",
                "status_details": None,
                "output": [],
                "usage": {"total_tokens": 3},
            },
        }
        assert _fill_response_shape(raw) is True
        filled = raw["response"]["usage"]
        assert filled["total_tokens"] == 3
        assert filled["input_tokens"] == 0
        assert filled["output_tokens"] == 0
        assert filled["input_token_details"] == {}
        assert filled["output_token_details"] == {}
        from pipecat.services.openai.realtime import events

        events.parse_server_event(json.dumps(raw))

    def test_floor_shape_fill_completes_a_failed_response(self):
        # The floor's handler reads ``status_details["error"]["message"]``
        # unguarded when a response failed, so a failed response without the
        # block would crash the receive loop and leave the session dead. The
        # fill must give the handler a message to surface.
        raw = {
            "type": "response.done",
            "event_id": "e",
            "response": {"id": "resp", "status": "failed"},
        }
        assert _fill_response_shape(raw) is True
        filled = raw["response"]
        assert filled["status_details"]["error"]["message"]
        from pipecat.services.openai.realtime import events

        events.parse_server_event(json.dumps(raw))


async def _run_voice_test(server, *, frames_to_send, **kwargs):
    """Run the service through a real pipeline against the local server."""
    service = UrunRealtimeVoiceService(api_key=server.api_key, base_url=server.url)
    return await run_test(
        service,
        frames_to_send=frames_to_send,
        # The pipeline runs at the session's PCM rate, so the audio
        # reaches the server verbatim, no resampler engaged on either
        # supported Pipecat version.
        pipeline_params=PipelineParams(audio_in_sample_rate=24000),
        start_timeout=5.0,
        **kwargs,
    )


class TestWire:
    """The service end to end against a real local voice-agent server."""

    async def test_agent_turn_plays_audio_and_transcript(self, voice_server):
        down, up = await _run_voice_test(
            voice_server,
            frames_to_send=[
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                # A beat for the scripted turn to reach the receive loop
                # before EndFrame tears the pipeline down.
                SleepFrame(sleep=0.5),
            ],
        )

        # The upgrade carried the org key as a bearer and the bound model on
        # the URL — uRun binds the session to it at upgrade time.
        (attempt,) = voice_server.upgrades
        assert attempt["auth"] == f"Bearer {TEST_KEY}"
        assert attempt["model"] == DEFAULT_URUN_VOICE_MODEL

        # The session was configured over the wire, exactly once, without a
        # model — the fake refuses an update naming one, so the fact this
        # update was accepted proves the strip happened. The defaults add
        # no audio config either: without one the endpoint transcribes
        # nothing, which is the voice-only shape.
        (update,) = voice_server.session_updates
        assert update["type"] == "session.update"
        assert "model" not in update["session"]
        assert "audio" not in update["session"]
        assert voice_server.transcription_configured is False

        # The audio reached the server continuously, silence included.
        assert voice_server.appended_audio == [AUDIO_CHUNK]

        # The agent's speech arrived as audio frames at the session's rate.
        audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
        assert [f.audio for f in audio_frames] == [TURN_AUDIO]
        assert all(f.sample_rate == 24000 for f in audio_frames)
        assert all(f.num_channels == 1 for f in audio_frames)

        # The agent's transcript arrived as text frames.
        text_frames = [f for f in down if isinstance(f, TTSTextFrame)]
        assert "".join(f.text for f in text_frames) == TURN_TEXT

        # The response closed the turn.
        assert any(isinstance(f, LLMFullResponseEndFrame) for f in down)

        # The server VAD events surfaced as the proposed turn frames.
        assert any(isinstance(f, ProposedUserStartedSpeakingFrame) for f in down)
        assert any(isinstance(f, ProposedUserStoppedSpeakingFrame) for f in down)

        # A clean run surfaces no error upstream.
        assert not any(isinstance(f, ErrorFrame) for f in up)

    async def test_done_only_transcript_still_arrives_as_text(self, voice_server):
        # Production traces show the endpoint sending an item's transcript
        # as a done event only, and the parent dispatches only deltas — so
        # the service must bridge the gap or the text never appears.
        voice_server.transcript_mode = "done_only"
        down, _ = await _run_voice_test(
            voice_server,
            frames_to_send=[
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
        )
        text_frames = [f for f in down if isinstance(f, TTSTextFrame)]
        assert "".join(f.text for f in text_frames) == TURN_TEXT
        # The speech itself is untouched by the rewrite.
        audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
        assert [f.audio for f in audio_frames] == [TURN_AUDIO]

    async def test_delta_plus_done_never_doubles_the_text(self, voice_server):
        # When an item's transcript streams as deltas and the done repeats
        # the whole text, the transcript must arrive exactly once.
        voice_server.transcript_mode = "delta_plus_done"
        down, _ = await _run_voice_test(
            voice_server,
            frames_to_send=[
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
        )
        text_frames = [f for f in down if isinstance(f, TTSTextFrame)]
        assert "".join(f.text for f in text_frames) == TURN_TEXT

    async def test_parallel_text_lane_is_dropped(self, voice_server):
        # The endpoint streams every transcript chunk twice: the audio
        # transcript lane and the text lane, with identical text. The parent
        # appends both lanes' frames to the conversation context, so the
        # text lane must be dropped or every assistant message's text
        # doubles. What survives is the transcript lane alone: its text
        # frames never append to the context themselves (the aggregator
        # appends the spoken text once through its TTS frames).
        down, _ = await _run_voice_test(
            voice_server,
            frames_to_send=[
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
        )
        text_frames = [f for f in down if isinstance(f, LLMTextFrame)]
        assert "".join(f.text for f in text_frames) == TURN_TEXT
        assert all(not f.append_to_context for f in text_frames)
        tts_frames = [f for f in down if isinstance(f, TTSTextFrame)]
        assert "".join(f.text for f in tts_frames) == TURN_TEXT

    async def test_empty_done_leaves_no_text_frames(self, voice_server):
        # A done with nothing in it means no transcript was produced: the
        # pipeline must not fabricate one. The reply is audio-only.
        voice_server.transcript_mode = "done_empty"
        down, _ = await _run_voice_test(
            voice_server,
            frames_to_send=[
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
        )
        assert not [f for f in down if isinstance(f, TTSTextFrame)]
        audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
        assert [f.audio for f in audio_frames] == [TURN_AUDIO]

    async def test_silence_is_sent_continuously(self, voice_server):
        # The endpoint does its own turn detection: the pipeline sends
        # whatever the mic captures, silence included, so the server's VAD
        # hears it. A silent chunk is sent exactly like a loud one.
        await _run_voice_test(
            voice_server,
            frames_to_send=[
                InputAudioRawFrame(audio=SILENCE_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
        )
        assert voice_server.appended_audio == [SILENCE_CHUNK]

    async def test_audio_from_another_rate_is_resampled(self, voice_server):
        # The session takes 24 kHz mono, but a transport can capture at any
        # rate. The service resamples to the session's rate before sending —
        # the floor parent sends the frame verbatim, so without this the
        # audio would reach the session mispitched. The chunk is 1024
        # samples at 48 kHz, so it arrives as 512 samples at 24 kHz: the
        # same duration, at the session's rate.
        chunk_48k = bytes(2048)
        await _run_voice_test(
            voice_server,
            frames_to_send=[
                InputAudioRawFrame(audio=chunk_48k, sample_rate=48000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
        )
        (sent,) = voice_server.appended_audio
        assert len(sent) == len(AUDIO_CHUNK)
        assert sent != chunk_48k

    async def test_stereo_audio_is_downmixed(self, voice_server):
        # The session takes mono PCM, but a transport can capture interleaved
        # stereo. The service averages the channels before sending — the
        # floor parent sends the frame verbatim, so without this one second
        # of stereo would reach the session as two seconds of wrong audio.
        left_samples = [1000] * 192
        right_samples = [-1000] * 192
        stereo = b"".join(
            struct.pack("<2h", lv, rv) for lv, rv in zip(left_samples, right_samples)
        )
        await _run_voice_test(
            voice_server,
            frames_to_send=[
                InputAudioRawFrame(audio=stereo, sample_rate=24000, num_channels=2),
                SleepFrame(sleep=0.5),
            ],
        )
        (sent,) = voice_server.appended_audio
        # The channels cancel to silence: a centered stereo capture keeps
        # its level, and the session receives half the bytes, mono.
        assert sent == b"\x00\x00" * 192
        assert len(sent) == len(stereo) // 2

    async def test_legacy_audio_alias_plays(self, voice_server):
        # The endpoint's legacy alias for output audio plays the same reply.
        voice_server.legacy_alias = True
        down, up = await _run_voice_test(
            voice_server,
            frames_to_send=[
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
        )
        audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
        assert [f.audio for f in audio_frames] == [TURN_AUDIO]
        assert not any(isinstance(f, ErrorFrame) for f in up)

    async def test_unmodeled_event_does_not_kill_the_session(self, voice_server):
        # An event with no Pipecat model: the adapter drops it and the turn
        # after it still plays.
        voice_server.inject_unknown = True
        down, up = await _run_voice_test(
            voice_server,
            frames_to_send=[
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
        )
        audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
        assert [f.audio for f in audio_frames] == [TURN_AUDIO]
        assert not any(isinstance(f, ErrorFrame) for f in up)

    async def test_server_error_event_surfaces_an_error_frame(self, voice_server):
        # A typed error event is fatal to the session and surfaces loudly —
        # never silence.
        voice_server.pending_error = {
            "type": "error",
            "event_id": "srv_error",
            "error": {
                "type": "invalid_request_error",
                "param": "session.model",
                "message": "a session.update must not name a model",
            },
        }
        down, up = await _run_voice_test(
            voice_server,
            frames_to_send=[
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
        )
        errors = [f for f in up if isinstance(f, ErrorFrame)]
        assert errors, "the error event must surface as an ErrorFrame, never silence"
        assert any("must not name a model" in (f.error or "") for f in errors)
        # The error ended the turn: nothing after it plays.
        assert not any(isinstance(f, TTSAudioRawFrame) for f in down)

    async def test_refused_session_update_names_a_model(self, voice_server):
        # The service's own session.update must not name a model — the fake
        # refuses such an update with a typed error, so a run that surfaces
        # no error proves the strip reached the wire.
        await _run_voice_test(
            voice_server,
            frames_to_send=[
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
        )
        (update,) = voice_server.session_updates
        assert update["type"] == "session.update"
        assert "model" not in update["session"]

    async def test_bad_key_refused_at_upgrade_surfaces_an_error_frame(self, voice_server):
        service = UrunRealtimeVoiceService(
            api_key="urun_sk_wrong",
            base_url=voice_server.url,
        )
        down, up = await run_test(
            service,
            frames_to_send=[SleepFrame(sleep=0.3)],
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
            start_timeout=5.0,
        )
        errors = [f for f in up if isinstance(f, ErrorFrame)]
        assert errors, "the 401 refusal must surface as an ErrorFrame, never silence"
        assert any("401" in (f.error or "") for f in errors)
        assert voice_server.appended_audio == []

    async def test_wrong_model_refused_at_upgrade_surfaces_an_error_frame(self, voice_server):
        # The model rides the connect URL; a model other than the bound one
        # is refused at the front door — the refusal a consumer must observe.
        service = UrunRealtimeVoiceService(
            api_key=voice_server.api_key,
            base_url=voice_server.url,
            model="other-voice-agent",
        )
        down, up = await run_test(
            service,
            frames_to_send=[SleepFrame(sleep=0.3)],
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
            start_timeout=5.0,
        )
        errors = [f for f in up if isinstance(f, ErrorFrame)]
        assert errors, "the 404 refusal must surface as an ErrorFrame, never silence"
        assert any("404" in (f.error or "") for f in errors)
        assert voice_server.appended_audio == []

    async def test_server_close_mid_session_surfaces_an_error_frame(self, voice_server):
        # The server ends the session after the turn; the pipeline's next
        # audio delivery meets the closed socket and surfaces loudly, and
        # the pipeline still tears down cleanly at EndFrame.
        voice_server.close_after_turn = True
        down, up = await _run_voice_test(
            voice_server,
            frames_to_send=[
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.3),
                InputAudioRawFrame(audio=SILENCE_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.2),
                # Audio keeps arriving after the close, as it does from a
                # live mic until the pipeline stops.
                InputAudioRawFrame(audio=SILENCE_CHUNK, sample_rate=24000, num_channels=1),
                InputAudioRawFrame(audio=SILENCE_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.3),
            ],
        )
        # The turn before the close played normally.
        audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
        assert [f.audio for f in audio_frames] == [TURN_AUDIO]
        # The closed socket surfaced loudly, never silence — once, not once
        # per audio frame delivered after the close.
        errors = [f for f in up if isinstance(f, ErrorFrame)]
        assert len(errors) == 1, [f.error for f in errors]

    async def test_input_transcription_rides_the_session_and_flows_upstream(self, voice_server):
        # The GA input-transcription config rides the parent's session
        # properties onto the wire, and the endpoint's transcription of the
        # user's speech comes back upstream: interim deltas, then the
        # completed transcript once.
        from pipecat.services.openai.realtime.events import (
            AudioConfiguration,
            AudioInput,
            InputAudioTranscription,
            SessionProperties,
        )

        # The model-free empty config: the session transcribes with the model
        # it is bound to, so the update must not name one — Pipecat's field
        # default is OpenAI's ``gpt-realtime-whisper``, which the endpoint
        # refuses. ``model_construct`` skips that default; validation cannot
        # produce it on any supported version (the field is a plain string).
        transcription = InputAudioTranscription.model_construct(model=None)
        service = UrunRealtimeVoiceService(
            api_key=voice_server.api_key,
            base_url=voice_server.url,
            settings=UrunRealtimeVoiceService.Settings(
                session_properties=SessionProperties(
                    audio=AudioConfiguration(input=AudioInput(transcription=transcription))
                )
            ),
        )
        # A silent lead gives the session update time to land before the
        # first append triggers the turn, so the fake knows transcription
        # is configured when it transcribes.
        down, up = await run_test(
            service,
            frames_to_send=[
                SleepFrame(sleep=0.3),
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
            start_timeout=5.0,
        )

        # The config reached the wire inside the session update — the GA
        # ``session.audio.input.transcription`` object — as the model-free
        # empty object, and named no session model.
        (update,) = voice_server.session_updates
        assert update["session"]["audio"]["input"]["transcription"] == {}
        assert "model" not in update["session"]["audio"]["input"]["transcription"]
        assert "model" not in update["session"]
        assert voice_server.transcription_config == {}
        assert voice_server.transcription_configured is True

        # The user's turn came back upstream: the deltas as interim frames
        # (fragments, joined = the whole turn) and the completed transcript
        # as one final frame.
        interims = [f for f in up if isinstance(f, InterimTranscriptionFrame)]
        assert "".join(f.text for f in interims) == INPUT_TEXT
        finals = [f for f in up if isinstance(f, TranscriptionFrame)]
        assert [f.text for f in finals] == [INPUT_TEXT]
        assert all(f.result.item_id == "item1" for f in interims + finals)

        # The agent's side of the session is unchanged.
        audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
        assert [f.audio for f in audio_frames] == [TURN_AUDIO]
        assert not any(isinstance(f, ErrorFrame) for f in up)

    async def test_a_transcription_model_mismatch_is_refused(self, voice_server):
        # Pipecat's default transcription config names OpenAI's
        # ``gpt-realtime-whisper``; the endpoint transcribes with the model
        # the session is bound to, so it refuses the mismatch with a typed
        # error — what production did to the config this example used to
        # send. The fake must catch it too, never silence.
        from pipecat.services.openai.realtime.events import (
            AudioConfiguration,
            AudioInput,
            InputAudioTranscription,
            SessionProperties,
        )

        service = UrunRealtimeVoiceService(
            api_key=voice_server.api_key,
            base_url=voice_server.url,
            settings=UrunRealtimeVoiceService.Settings(
                session_properties=SessionProperties(
                    audio=AudioConfiguration(
                        input=AudioInput(transcription=InputAudioTranscription())
                    )
                )
            ),
        )
        down, up = await run_test(
            service,
            frames_to_send=[
                SleepFrame(sleep=0.3),
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
            start_timeout=5.0,
        )
        # The update was refused: never applied, never answered.
        assert voice_server.session_updates == []
        assert voice_server.transcription_configured is None
        # The refusal surfaced loudly, naming the mismatched config.
        errors = [f for f in up if isinstance(f, ErrorFrame)]
        assert any(
            "input_audio_transcription.model" in (f.error or "")
            and "bound model" in (f.error or "")
            for f in errors
        ), [f.error for f in errors]
        # The refusal ended the session: the turn never played.
        assert not any(isinstance(f, TTSAudioRawFrame) for f in down)


class TestTranscriptPreview:
    """The display-preview opt-in: the vendor event on the wire, the
    adapter's routing of the server side, and the service's turn/revision
    state machine — each revision REPLACES the shown hypothesis, stale and
    replayed revisions are dropped, and the completed transcript wins."""

    def _transcription_settings(self):
        from pipecat.services.openai.realtime.events import (
            AudioConfiguration,
            AudioInput,
            InputAudioTranscription,
            SessionProperties,
        )

        # The model-free empty config, as the input-transcription tests
        # build it: the session transcribes with the model it is bound to.
        transcription = InputAudioTranscription.model_construct(model=None)
        return UrunRealtimeVoiceService.Settings(
            session_properties=SessionProperties(
                audio=AudioConfiguration(input=AudioInput(transcription=transcription))
            )
        )

    # -- the adapter in isolation -------------------------------------------

    @staticmethod
    def _preview(rev: int, text: str, start_ms: int = 0) -> dict:
        """One preview event in the vendor's wire shape."""
        return {
            "type": "urun.transcript_preview",
            "event_id": f"e{rev}",
            "start_ms": start_ms,
            "rev": rev,
            "text": text,
        }

    @staticmethod
    def _is_preview(frame) -> bool:
        """Whether the frame is an interim carrying a preview revision."""
        return isinstance(frame, InterimTranscriptionFrame) and isinstance(
            frame.result, TranscriptPreviewResult
        )

    async def test_a_preview_event_reaches_the_handler_never_the_parent(self):
        seen = []

        async def handler(**kw):
            seen.append(kw)

        adapter = _ServerEventAdapter(None, on_transcript_preview=handler)
        consumed = await adapter._maybe_forward_preview(json.dumps(self._preview(2, "hello", 40)))
        assert consumed is True
        assert seen == [{"text": "hello", "rev": 2, "start_ms": 40}]

    async def test_a_malformed_preview_is_dropped_never_fatal(self):
        seen = []

        async def handler(**kw):
            seen.append(kw)

        adapter = _ServerEventAdapter(None, on_transcript_preview=handler)
        for bad in (
            {"type": "urun.transcript_preview", "event_id": "e", "rev": 1},
            {"type": "urun.transcript_preview", "event_id": "e", "rev": "2", "text": "x"},
            {"type": "urun.transcript_preview", "event_id": "e", "rev": True, "text": "x"},
            {"type": "urun.transcript_preview", "event_id": "e", "rev": 1, "text": 42},
            {
                "type": "urun.transcript_preview",
                "event_id": "e",
                "rev": 1,
                "text": "x",
                "start_ms": "soon",
            },
        ):
            assert await adapter._maybe_forward_preview(json.dumps(bad)) is True
        assert seen == []

    async def test_an_unwanted_preview_is_dropped(self):
        adapter = _ServerEventAdapter(None)
        consumed = await adapter._maybe_forward_preview(
            json.dumps({"type": "urun.transcript_preview", "event_id": "e", "rev": 1, "text": "x"})
        )
        assert consumed is True

    async def test_a_failing_preview_handler_cannot_kill_the_loop(self):
        async def broken(**kw):
            raise RuntimeError("display blew up")

        adapter = _ServerEventAdapter(None, on_transcript_preview=broken)
        consumed = await adapter._maybe_forward_preview(
            json.dumps({"type": "urun.transcript_preview", "event_id": "e", "rev": 1, "text": "x"})
        )
        assert consumed is True

    def test_the_opt_in_refusal_is_swallowed_but_other_errors_are_not(self):
        adapter = _ServerEventAdapter(None)
        for code in ("unknown_event", "preview_unsupported"):
            message = f"event type urun.transcript_preview is not supported ({code})"
            refused = adapter._adapt(
                json.dumps(
                    {
                        "type": "error",
                        "event_id": "e",
                        "error": {
                            "type": "invalid_request_error",
                            "code": code,
                            "message": message,
                            "param": None,
                        },
                    }
                )
            )
            assert refused is None
        # An error that does not name the opt-in rides through untouched —
        # only the preview feature's own refusals are absorbed.
        other = adapter._adapt(
            json.dumps(
                {
                    "type": "error",
                    "event_id": "e",
                    "error": {
                        "type": "invalid_request_error",
                        "code": "unknown_event",
                        "message": "event type session.ping is not supported by this adapter",
                        "param": None,
                    },
                }
            )
        )
        assert other is not None

    # -- the service end to end ---------------------------------------------

    async def test_the_opt_in_rides_the_connect_and_revisions_replace_upstream(self, voice_server):
        voice_server.preview_script = [
            {"start_ms": 0, "rev": 1, "text": "What is"},
            {"start_ms": 0, "rev": 2, "text": "What is two plus"},
            {"start_ms": 0, "rev": 3, "text": "What is two plus three?"},
        ]
        service = UrunRealtimeVoiceService(
            api_key=voice_server.api_key,
            base_url=voice_server.url,
            settings=self._transcription_settings(),
            transcript_preview=True,
        )
        down, up = await run_test(
            service,
            frames_to_send=[
                SleepFrame(sleep=0.3),
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
            start_timeout=5.0,
        )

        # The opt-in went out on the wire exactly once, enabled.
        assert voice_server.preview_opt_ins == [
            {"type": "urun.transcript_preview", "enabled": True}
        ]
        assert voice_server.preview_enabled is True

        # Each revision arrived as its own interim frame, marked as a
        # preview: the whole hypothesis, in order, replacing — never a
        # fragment of a running total.
        previews = [
            f
            for f in up
            if self._is_preview(f)
        ]
        assert [(f.text, f.result.rev, f.result.start_ms, f.result.item_id) for f in previews] == [
            ("What is", 1, 0, None),
            ("What is two plus", 2, 0, None),
            ("What is two plus three?", 3, 0, None),
        ]

        # The plain transcription deltas still flow beside the previews,
        # and the completed transcript commits once, as before.
        deltas = [
            f
            for f in up
            if isinstance(f, InterimTranscriptionFrame) and not self._is_preview(f)
        ]
        assert "".join(f.text for f in deltas) == INPUT_TEXT
        finals = [f for f in up if isinstance(f, TranscriptionFrame)]
        assert [f.text for f in finals] == [INPUT_TEXT]
        assert not any(isinstance(f, ErrorFrame) for f in up)
        assert any(isinstance(f, TTSAudioRawFrame) for f in down)

    async def test_stale_and_unchanged_revisions_are_dropped(self, voice_server):
        voice_server.preview_script = [
            {"start_ms": 0, "rev": 1, "text": "first"},
            {"start_ms": 0, "rev": 2, "text": "first"},  # unchanged: no re-render
            {"start_ms": 0, "rev": 3, "text": "second"},
            {"start_ms": 0, "rev": 2, "text": "third"},  # stale: already superseded
        ]
        service = UrunRealtimeVoiceService(
            api_key=voice_server.api_key,
            base_url=voice_server.url,
            settings=self._transcription_settings(),
            transcript_preview=True,
        )
        _, up = await run_test(
            service,
            frames_to_send=[
                SleepFrame(sleep=0.3),
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
            start_timeout=5.0,
        )
        previews = [
            f
            for f in up
            if self._is_preview(f)
        ]
        assert [(f.text, f.result.rev) for f in previews] == [("first", 1), ("second", 3)]

    async def test_a_new_utterance_restarts_the_revisions(self, voice_server):
        # Two turns: the second's revisions restart at 1 — a new utterance
        # is a new display turn, so its first revision is not mistaken for
        # the previous utterance's stale one.
        voice_server.turns = [
            {"input_transcript": "one", "previews": [{"start_ms": 0, "rev": 1, "text": "one"}]},
            {"input_transcript": "two", "previews": [{"start_ms": 900, "rev": 1, "text": "two"}]},
        ]
        service = UrunRealtimeVoiceService(
            api_key=voice_server.api_key,
            base_url=voice_server.url,
            settings=self._transcription_settings(),
            transcript_preview=True,
        )
        _, up = await run_test(
            service,
            frames_to_send=[
                SleepFrame(sleep=0.3),
                # Turn one fires on the first loud append; enough silence
                # between appends lets the second loud one fire turn two.
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                InputAudioRawFrame(audio=SILENCE_CHUNK, sample_rate=24000, num_channels=1),
                InputAudioRawFrame(audio=SILENCE_CHUNK, sample_rate=24000, num_channels=1),
                InputAudioRawFrame(audio=SILENCE_CHUNK, sample_rate=24000, num_channels=1),
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
            start_timeout=5.0,
        )
        assert voice_server.turns_emitted == 2
        previews = [
            f
            for f in up
            if self._is_preview(f)
        ]
        assert [(f.text, f.result.rev, f.result.start_ms) for f in previews] == [
            ("one", 1, 0),
            ("two", 1, 900),
        ]

    async def test_a_straggler_after_the_completed_transcript_is_dropped(self, voice_server):
        voice_server.preview_script = [{"start_ms": 0, "rev": 1, "text": "during"}]
        voice_server.preview_straggler = {"start_ms": 0, "rev": 2, "text": "late"}
        service = UrunRealtimeVoiceService(
            api_key=voice_server.api_key,
            base_url=voice_server.url,
            settings=self._transcription_settings(),
            transcript_preview=True,
        )
        _, up = await run_test(
            service,
            frames_to_send=[
                SleepFrame(sleep=0.3),
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
            start_timeout=5.0,
        )
        # The completed transcript won: the replayed revision of the
        # finished utterance never re-opens its display turn.
        previews = [
            f
            for f in up
            if self._is_preview(f)
        ]
        assert [(f.text, f.result.rev) for f in previews] == [("during", 1)]
        finals = [f for f in up if isinstance(f, TranscriptionFrame)]
        assert [f.text for f in finals] == [INPUT_TEXT]

    async def test_an_endpoint_without_the_feature_keeps_the_session_alive(self, voice_server):
        # An endpoint that predates the opt-in answers unknown_event — a
        # fatal error event for the parent's loop, so the adapter must
        # swallow exactly that answer and carry on with plain captions.
        voice_server.supports_preview = False
        service = UrunRealtimeVoiceService(
            api_key=voice_server.api_key,
            base_url=voice_server.url,
            settings=self._transcription_settings(),
            transcript_preview=True,
        )
        down, up = await run_test(
            service,
            frames_to_send=[
                SleepFrame(sleep=0.3),
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
            start_timeout=5.0,
        )
        assert len(voice_server.preview_opt_ins) == 1
        assert not any(isinstance(f, ErrorFrame) for f in up), [
            f.error for f in up if isinstance(f, ErrorFrame)
        ]
        deltas = [f for f in up if isinstance(f, InterimTranscriptionFrame)]
        assert "".join(f.text for f in deltas) == INPUT_TEXT
        finals = [f for f in up if isinstance(f, TranscriptionFrame)]
        assert [f.text for f in finals] == [INPUT_TEXT]
        assert any(isinstance(f, TTSAudioRawFrame) for f in down)

    async def test_no_opt_in_without_transcript_preview(self, voice_server):
        # Not opted in: no vendor event goes out, and a rogue server's
        # preview events reach no consumer — the session runs exactly as
        # without the feature.
        voice_server.preview_enabled = True
        voice_server.preview_script = [{"start_ms": 0, "rev": 1, "text": "rogue"}]
        service = UrunRealtimeVoiceService(
            api_key=voice_server.api_key,
            base_url=voice_server.url,
            settings=self._transcription_settings(),
        )
        _, up = await run_test(
            service,
            frames_to_send=[
                SleepFrame(sleep=0.3),
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
            start_timeout=5.0,
        )
        assert voice_server.preview_opt_ins == []
        assert not any(
            self._is_preview(f) for f in up
        )
        deltas = [f for f in up if isinstance(f, InterimTranscriptionFrame)]
        assert "".join(f.text for f in deltas) == INPUT_TEXT


class TestServerOwnedTurns:
    """The standard pipeline shape on an endpoint that owns its turns.

    The voice-agent endpoint creates every response itself, refuses a
    client ``response.create`` and answers a truncate of its reply with
    ``item_not_found`` — both non-fatal. A pipeline with Pipecat's context
    aggregators asks for a response on its first context and truncates on
    every barge-in, so the session must neither send those requests nor
    die over their refusals.
    """

    async def _run_standard_pipeline(self, server):
        from pipecat.frames.frames import LLMRunFrame
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.processors.aggregators.llm_context import LLMContext
        from pipecat.processors.aggregators.llm_response_universal import (
            LLMContextAggregatorPair,
        )

        service = UrunRealtimeVoiceService(api_key=server.api_key, base_url=server.url)
        context = LLMContext()
        user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)
        pipeline = Pipeline([user_aggregator, service, assistant_aggregator])
        return await run_test(
            pipeline,
            frames_to_send=[
                # The aggregators' "run the LLM now": the service's first
                # response request, which the endpoint would refuse.
                LLMRunFrame(),
                SleepFrame(sleep=0.3),
                # Two agent turns: the second one's speech start lands while
                # the first reply is still the tracked audio — a barge-in,
                # on which the parent truncates the reply.
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.3),
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
            start_timeout=5.0,
        )

    async def test_reported_posture_sends_no_create_or_truncate(self, voice_server):
        voice_server.owns_turns = True
        down, up = await self._run_standard_pipeline(voice_server)

        assert voice_server.response_creates == 0
        assert voice_server.truncates == 0
        # The conversation was still set up: the session update went out.
        assert voice_server.session_updates
        # Both server-initiated replies played; the session never died.
        audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
        assert [f.audio for f in audio_frames] == [TURN_AUDIO, TURN_AUDIO]
        assert not any(isinstance(f, ErrorFrame) for f in up), [
            f.error for f in up if isinstance(f, ErrorFrame)
        ]

    async def test_refusals_are_non_fatal_when_the_posture_is_unreported(self, voice_server):
        # session.created carries no posture: the first create goes out and
        # is refused; the refusal teaches the service, and the session plays
        # on with no truncate sent after it.
        voice_server.owns_turns = True
        voice_server.owns_turns_reported = False
        down, up = await self._run_standard_pipeline(voice_server)

        assert voice_server.response_creates == 1
        assert voice_server.truncates == 0
        audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
        assert [f.audio for f in audio_frames] == [TURN_AUDIO, TURN_AUDIO]
        assert not any(isinstance(f, ErrorFrame) for f in up), [
            f.error for f in up if isinstance(f, ErrorFrame)
        ]

    async def test_a_client_owned_session_still_gets_its_requests(self, voice_server):
        # Without the posture the service behaves as Pipecat's parent does:
        # the run asks for a response, and the barge-in truncates the reply.
        down, up = await self._run_standard_pipeline(voice_server)
        assert voice_server.response_creates == 1
        assert voice_server.truncates >= 1

    async def test_a_late_first_context_is_not_replayed_into_the_session(self, voice_server):
        # The restaurant example's shape: context aggregators, a tool, and no
        # LLMRunFrame, so the service's first context arrives only after the
        # endpoint's conversation has begun (after a reply on Pipecat 1.11,
        # after the first tool result on the current version). That context
        # mirrors the endpoint's own conversation: it must not be replayed
        # into the live session as a "previously saved conversation" message
        # or a second session update, and the tool result must still go back
        # as the call's output.
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.processors.aggregators.llm_context import LLMContext
        from pipecat.processors.aggregators.llm_response_universal import (
            LLMContextAggregatorPair,
        )

        after_tool = bytes([9, 8, 7, 6]) * 12
        voice_server.owns_turns = True
        voice_server.turns = [
            {"chunks": [TURN_AUDIO], "transcript": TURN_TEXT, "user_item": True},
            {
                "function_call": {
                    "name": "update_cart",
                    "call_id": "call_1",
                    "arguments": '{"lemonades": 2}',
                },
                "after_tool": [after_tool],
                "user_item": True,
            },
        ]
        calls = []

        async def update_cart(params):
            calls.append(params.arguments)
            await params.result_callback({"lemonades": 2, "total_usd": 6})

        service = UrunRealtimeVoiceService(api_key=voice_server.api_key, base_url=voice_server.url)
        service.register_function("update_cart", update_cart)
        user_aggregator, assistant_aggregator = LLMContextAggregatorPair(LLMContext())
        loud = InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1)
        silent = InputAudioRawFrame(audio=SILENCE_CHUNK, sample_rate=24000, num_channels=1)
        down, up = await run_test(
            Pipeline([user_aggregator, service, assistant_aggregator]),
            frames_to_send=[
                SleepFrame(sleep=0.3),
                loud,
                SleepFrame(sleep=0.3),
                *[silent] * voice_server.turn_gap,
                loud,
                SleepFrame(sleep=0.8),
            ],
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
            start_timeout=5.0,
        )

        assert calls == [{"lemonades": 2}]
        await _wait_until(lambda: voice_server.items_created)
        outputs = [
            item for item in voice_server.items_created if item["type"] == "function_call_output"
        ]
        assert [(item["call_id"], json.loads(item["output"])) for item in outputs] == [
            ("call_1", {"lemonades": 2, "total_usd": 6})
        ]
        assert [item for item in voice_server.items_created if item["type"] == "message"] == []
        assert len(voice_server.session_updates) == 1
        assert voice_server.response_creates == 0
        # The endpoint's reply to the result played.
        played = [f.audio for f in down if isinstance(f, TTSAudioRawFrame)]
        assert played == [TURN_AUDIO, after_tool]
        assert not any(isinstance(f, ErrorFrame) for f in up), [
            f.error for f in up if isinstance(f, ErrorFrame)
        ]


class TestClosure:
    """The session's lifecycle: a clean end closes the socket."""

    async def test_end_frame_closes_the_session(self, voice_server):
        # EndFrame tears the pipeline down and disconnects the session: the
        # server sees the socket close, not a hung connection.
        await _run_voice_test(
            voice_server,
            frames_to_send=[
                InputAudioRawFrame(audio=AUDIO_CHUNK, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.5),
            ],
        )
        await _wait_until(lambda: voice_server.closed)
        assert voice_server.closed

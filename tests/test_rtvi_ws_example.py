# SPDX-License-Identifier: BSD 2-Clause License
#
"""Tests for the RTVI WebSocket bot example.

The bot is the example's own wiring — the single-client WebSocket server
transport, the voice-agent pipeline, Pipecat's default RTVI support — driven
end to end against a local fake of the uRun voice-agent endpoint, with no
network, no hub, and no model. A real WebSocket client speaks the RTVI wire
the ``@pipecat-ai`` JavaScript client speaks (the protobuf frame envelope,
RTVI messages as JSON inside it): it dials, sends ``client-ready``, receives
``bot-ready``, streams audio, and observes the session's transcripts and the
reply audio arrive as RTVI messages and audio frames. Offline checks pin the
surface a consumer can verify without a connection: the pipeline is the
three-processor voice shape and the captions/preview settings are the
session settings they claim to be.
"""

import asyncio
import json
import socket
import struct

import pipecat.frames.protobufs.frames_pb2 as frame_protos
import pytest
from loguru import logger
from pipecat.frames.frames import EndFrame
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.workers.runner import WorkerRunner
from websockets.asyncio.client import connect as websocket_connect

from test_voice_service import (
    INPUT_TEXT,
    TEST_KEY,
    TURN_AUDIO,
    TURN_TEXT,
    FakeUrunVoiceServer,
    _wait_until,
)
from urun_pipecat import DEFAULT_URUN_VOICE_MODEL, UrunRealtimeVoiceService
from urun_pipecat.examples import rtvi_ws

logger.remove()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _rtvi_message(payload: dict) -> bytes:
    """One RTVI message as the JS client sends it: JSON inside the frame."""
    frame = frame_protos.Frame(message={"data": json.dumps(payload)})
    return frame.SerializeToString()


def _audio_message(audio: bytes, sample_rate: int = 16000) -> bytes:
    frame = frame_protos.Frame(audio={"audio": audio, "sample_rate": sample_rate})
    return frame.SerializeToString()


class RtvitestClient:
    """A minimal RTVI client over the bot's WebSocket, in the JS client's wire."""

    def __init__(self, ws):
        self._ws = ws
        self.messages: list[dict] = []
        self.audio: list[bytes] = []

    async def send_client_ready(self):
        await self._ws.send(
            _rtvi_message(
                {
                    "label": "rtvi-ai",
                    "type": "client-ready",
                    "id": "test-ready",
                    "data": {"version": "2.4.0", "about": {"library": "urun-pipecat-tests"}},
                }
            )
        )

    async def send_audio(self, audio: bytes):
        await self._ws.send(_audio_message(audio))

    async def recv(self, timeout: float = 10.0):
        """One inbound frame, decoded: an RTVI message, audio, or None."""
        raw = await asyncio.wait_for(self._ws.recv(), timeout)
        frame = frame_protos.Frame.FromString(raw)
        which = frame.WhichOneof("frame")
        if which == "message":
            message = json.loads(frame.message.data)
            self.messages.append(message)
            return ("message", message)
        if which == "audio":
            self.audio.append(frame.audio.audio)
            return ("audio", frame.audio.audio)
        return (which, frame)


@pytest.fixture
async def voice_server():
    """uRun's voice-agent realtime session, as a real local WebSocket server."""
    server = await FakeUrunVoiceServer(model=DEFAULT_URUN_VOICE_MODEL, api_key=TEST_KEY).start()
    yield server
    await server.close()


@pytest.fixture
async def bot(voice_server):
    """The example's bot, serving one client on an ephemeral local port."""
    port = _free_port()
    transport = rtvi_ws.build_transport("127.0.0.1", port)
    worker = PipelineWorker(
        rtvi_ws.build_pipeline(
            transport,
            api_key=TEST_KEY,
            base_url=voice_server.url,
        ),
        params=PipelineParams(
            audio_in_sample_rate=rtvi_ws.INPUT_SAMPLE_RATE,
            audio_out_sample_rate=rtvi_ws.SAMPLE_RATE,
        ),
    )
    runner = WorkerRunner()
    await runner.add_workers(worker)
    task = asyncio.create_task(runner.run())
    client = None
    try:
        # The transport's WebSocket server comes up as the pipeline starts;
        # poll the dial rather than guess the moment.
        ws = None
        for _ in range(50):
            try:
                ws = await websocket_connect(f"ws://127.0.0.1:{port}")
                break
            except OSError:
                await asyncio.sleep(0.05)
        if ws is None:
            raise AssertionError("the bot's WebSocket never came up")
        client = RtvitestClient(ws)
        yield client, port
    finally:
        if client is not None:
            await client._ws.close()
        await worker.queue_frame(EndFrame())
        await _wait_until(lambda: task.done())
        if not task.done():
            task.cancel()


class TestOffline:
    """The parts a consumer can check without a connection."""

    def test_build_pipeline_offline(self, voice_server):
        transport = rtvi_ws.build_transport("127.0.0.1", _free_port())
        pipeline = rtvi_ws.build_pipeline(transport, api_key=TEST_KEY, base_url=voice_server.url)
        # The pipeline's own source and sink bookend the example's three
        # processors.
        processors = pipeline.processors[1:-1]
        assert len(processors) == 3
        transport_input, service, transport_output = processors
        assert transport_input is transport.input()
        assert isinstance(service, UrunRealtimeVoiceService)
        assert service._settings.model == "voice-agent"
        assert transport_output is transport.output()

    def test_no_captions_sends_no_transcription_config(self):
        assert rtvi_ws.voice_settings(False) is None


@pytest.mark.usefixtures("bot")
class TestSessionFlow:
    """The handshake and one scripted turn, end to end over the wire."""

    async def test_handshake_bot_ready(self, bot):
        client, _ = bot
        await client.send_client_ready()
        kind, message = await client.recv()
        assert kind == "message"
        assert message["label"] == "rtvi-ai"
        assert message["type"] == "bot-ready"
        assert message["data"]["version"].startswith("2.")

    async def test_audio_up_transcripts_and_reply_down(self, bot, voice_server):
        client, _ = bot
        await client.send_client_ready()
        await _until_message(client, "bot-ready")

        # Loud audio: the fake starts its scripted turn on the first append
        # whose peak crosses its voice threshold.
        tone = struct.pack("<h", 8000) * 160  # 10 ms of loud tone at 16 kHz
        for _ in range(30):
            await client.send_audio(tone)
        await _wait_until(lambda: voice_server.appended_audio)

        # The user's turn transcript (the session's own input
        # transcription) reaches the client: partial fragments first, then
        # the turn's final text.
        while True:
            user = await _until_message(client, "stt-raw-text", "user-transcription")
            if (user.get("data") or {}).get("final"):
                break
        assert INPUT_TEXT in user["data"]["text"]

        # The agent's reply text streams as pieces and the reply audio both
        # arrive: collect one turn's text pieces up to the turn end.
        pieces: list[str] = []
        while True:
            kind, payload = await client.recv()
            if kind != "message":
                continue
            mtype = payload.get("type")
            if mtype in ("bot-transcription", "bot-llm-text", "bot-tts-text", "bot-output"):
                pieces.append(str((payload.get("data") or {}).get("text", "")))
            elif mtype == "bot-stopped-speaking":
                break
        assert TURN_TEXT in "".join(pieces)
        await _until_audio(client)
        assert TURN_AUDIO in b"".join(client.audio)


async def _until_message(client, *types, timeout: float = 10.0):
    """The first inbound RTVI message whose type is one of ``types``."""
    while True:
        kind, payload = await client.recv(timeout)
        if kind == "message" and payload.get("type") in types:
            return payload


async def _until_audio(client, timeout: float = 10.0):
    while True:
        kind, payload = await client.recv(timeout)
        if kind == "audio":
            return payload

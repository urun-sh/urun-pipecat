#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Serve the voice-agent pipeline to a browser RTVI client over WebSocket.

    python -m urun_pipecat.examples.rtvi_ws --port 8765

A thin bot around the same speech-to-speech pipeline the local microphone
example runs: one ``UrunRealtimeVoiceService`` session inside a Pipecat
pipeline, fronted by Pipecat's single-client WebSocket server transport.
Pipecat's worker adds RTVI support to that pipeline by default, so any
RTVI client — the ``@pipecat-ai/client-js`` browser SDK among them — can
drive the bot: mic audio up, spoken reply and transcripts down.

The client connects directly to ``ws://host:port`` — this example serves
no HTTP handshake endpoint — and shows the user's live and final
transcripts plus the agent's transcript, each mapped by RTVI from the
voice session's own frames (input transcription partials and finals, and
the reply text).

One client at a time: the transport rejects a second connection while
the first session runs, and a disconnect ends the pipeline.

Environment variables:

- ``URUN_API_KEY`` (required) — a uRun organization API key.
- ``URUN_REALTIME_URL``-shaped override — pass ``--base-url`` to point
  the voice session at another realtime endpoint (how the tests target a
  local fake).
"""

import argparse
import asyncio
import os
import sys

import pipecat.frames.protobufs.frames_pb2 as frame_protos
from loguru import logger
from pipecat.frames.frames import EndFrame, InputAudioRawFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.services.openai.realtime.events import (
    AudioConfiguration,
    AudioInput,
    InputAudioTranscription,
    SessionProperties,
)
from pipecat.transports.websocket.server import (
    SingleClientWebsocketServerParams,
    SingleClientWebsocketServerTransport,
)
from pipecat.workers.runner import WorkerRunner

from urun_pipecat import URUN_REALTIME_URL, UrunRealtimeVoiceService

SAMPLE_RATE = 24000
"""The voice session's output rate; the browser plays what arrives."""

INPUT_SAMPLE_RATE = 16000
"""The browser transport's capture rate (the client resamples as it records)."""


class ClientAudioFrameSerializer(ProtobufFrameSerializer):
    """The protobuf serializer with the JS client's audio frames made valid.

    The ``@pipecat-ai/websocket-transport`` client omits ``numChannels``
    when it serializes its audio (the protobuf field then reads 0), and the
    parent serializer's frame math divides by that number, so the bot's
    input transport dies with a ``ZeroDivisionError`` on the client's very
    first audio frame. The browser transport is always mono, so restore the
    channel count a mono capture has — the fix belongs upstream (in the
    client transport's serializer or the parent's frame math); this
    subclass is the bridge until it lands.
    """

    async def deserialize(self, data: str | bytes):
        # The audio path is rebuilt here rather than patched after the fact:
        # the parent constructs the frame (and its frame math runs in the
        # constructor) before returning, so the zero arrives too late to fix.
        frame = frame_protos.Frame.FromString(data)  # type: ignore[attr-defined]
        if frame.WhichOneof("frame") == "audio":
            audio = frame.audio
            return InputAudioRawFrame(
                bytes(audio.audio), audio.sample_rate, audio.num_channels or 1
            )
        return await super().deserialize(data)


def voice_settings(user_captions: bool) -> UrunRealtimeVoiceService.Settings | None:
    """The session settings one shared voice-agent session needs.

    The same config the microphone example sends: the model-free empty
    ``session.audio.input.transcription`` object, so the one session also
    transcribes the user's speech — the endpoint transcribes with the model
    the session is bound to, and rejects an update naming another one.
    ``None`` sends no transcription config, so the session transcribes
    nothing and the client sees no user transcript.
    """
    if not user_captions:
        return None
    transcription = InputAudioTranscription.model_construct(model=None)
    return UrunRealtimeVoiceService.Settings(
        session_properties=SessionProperties(
            audio=AudioConfiguration(input=AudioInput(transcription=transcription))
        )
    )


def build_pipeline(
    transport: SingleClientWebsocketServerTransport,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    user_captions: bool = True,
    on_session_event=None,
) -> Pipeline:
    """The RTVI bot's pipeline: the transport, the service, the transport.

    ``api_key`` and ``base_url`` default to the uRun key environment and
    the hosted voice-agent endpoint; the overrides exist so tests can
    target a local fake of the endpoint. ``user_captions`` turns the
    session's own input transcription on (the default) or off.

    The endpoint's replaceable hypothesis previews are deliberately NOT
    opted into: RTVI carries the user transcript as partial deltas plus a
    final, and the preview is a whole-text replacement — the two interim
    semantics cannot both ride the same RTVI partials, so the bot stays on
    the delta semantics the RTVI wire was built for.
    """
    service = UrunRealtimeVoiceService(
        model="voice-agent",
        api_key=api_key,
        base_url=base_url or URUN_REALTIME_URL,
        session_events=on_session_event,
        settings=voice_settings(user_captions),
    )
    return Pipeline([transport.input(), service, transport.output()])


def build_transport(host: str, port: int) -> SingleClientWebsocketServerTransport:
    """The single-client WebSocket server transport the RTVI client dials.

    The protobuf frame serializer is the wire the ``@pipecat-ai``
    JavaScript WebSocket transport speaks: RTVI control messages ride it
    as JSON text inside the frame envelope, audio as raw PCM frames.
    """
    return SingleClientWebsocketServerTransport(
        SingleClientWebsocketServerParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            audio_out_sample_rate=SAMPLE_RATE,
            serializer=ClientAudioFrameSerializer(),
        ),
        host=host,
        port=port,
    )


async def serve(
    *,
    host: str = "localhost",
    port: int = 8765,
    api_key: str | None = None,
    base_url: str | None = None,
    user_captions: bool = True,
) -> None:
    """Serve the pipeline to one client at a time until cancelled.

    The worker adds RTVI support itself (its default), so the only bot
    code here is the session's lifecycle: a disconnect ends the pipeline,
    and the next client dials a fresh one.
    """
    transport = build_transport(host, port)
    worker = PipelineWorker(
        build_pipeline(
            transport,
            api_key=api_key,
            base_url=base_url,
            user_captions=user_captions,
        ),
        params=PipelineParams(
            audio_in_sample_rate=INPUT_SAMPLE_RATE, audio_out_sample_rate=SAMPLE_RATE
        ),
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("RTVI client connected")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("RTVI client disconnected; ending the session")
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    logger.info(f"RTVI WebSocket bot listening on ws://{host}:{port}")
    await runner.run()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--no-captions",
        action="store_true",
        help="Voice only: no input transcription on the session",
    )
    args = parser.parse_args()
    if not os.environ.get("URUN_API_KEY"):
        print("error: URUN_API_KEY is not set", file=sys.stderr)
        raise SystemExit(2)
    try:
        asyncio.run(
            serve(
                host=args.host,
                port=args.port,
                user_captions=not args.no_captions,
            )
        )
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

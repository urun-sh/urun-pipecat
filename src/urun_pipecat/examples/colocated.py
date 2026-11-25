#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Colocated uRun voice bot example: one session for the whole conversation.

The foundational example runs three services on three network lanes — a
realtime transcription session, a chat-completions stream, a speech call —
so every turn pays three round trips. This example wraps the very same
pipeline with :func:`urun_pipecat.UrunColocated`, moving the conversation
onto one uRun speech-to-speech session: the three models share one GPU
stack behind a single duplex WebSocket (the GPT-Live protocol), audio goes
up one socket, transcripts and speech come back down it.

The wrap is recognition, not rewriting: the pipeline is built exactly as
the standalone one is, from the same services (any OpenAI-shaped services
whose models and endpoints uRun can colocate wrap the same way), and
``UrunColocated`` returns a new pipeline that keeps the transport
processors and the LLM context aggregators. The models are the same three
models — pinning the colocatable trio below is the only model choice this
example makes.

``UrunColocated`` fails hard and never falls back on its own: when the
pipeline cannot be colocated it raises ``UrunColocationError`` and leaves
the original pipeline untouched. The application — this example — owns the
fallback, and the try/except below is the spec for that in code: catch the
typed error, log the downgrade loudly, and keep serving the same three
models on the untouched standalone pipeline.

Two behaviours differ on the colocated path, and the wrap logs both at
wrap time: the colocated session speaks the pool's configured default
voice (the TTS ``voice`` setting has no effect on it), and the session
responds only to spoken audio — a text-injected kickoff turn
(``LLMRunFrame``) has no wire path, so this example has none and the
conversation starts when the user speaks.

Environment variables:

- ``URUN_API_KEY`` (required) — a uRun organization API key.
- ``DAILY_ROOM_URL`` (required) — an existing Daily room URL.
- ``DAILY_TOKEN`` (optional) — a Daily meeting token.
- ``URUN_BASE_URL`` (optional) — base URL of the chat and speech lanes,
  overriding the hosted default.
- ``URUN_STT_BASE_URL`` (optional) — WebSocket base URL of the realtime
  transcription lane, overriding the hosted default. The colocated
  session is derived from the chat/speech host, so an override here must
  share that host for the wrap to accept the pipeline.
- ``URUN_MODEL``, ``URUN_TTS_MODEL``, ``URUN_STT_MODEL`` (optional) —
  model ids from ``GET /v1/models``, overriding the colocatable trio
  pinned below (an override uRun cannot colocate makes the wrap refuse —
  and this example falls back to standalone, loudly).

Install the example extras (Daily transport, Silero VAD) with
``pip install "urun-pipecat[example]"`` and run with::

    python -m urun_pipecat.examples.colocated
"""

import asyncio
import os
import sys

from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.transports.daily.transport import DailyParams, DailyTransport
from pipecat.workers.runner import WorkerRunner

from urun_pipecat import UrunColocated, UrunColocationError
from urun_pipecat.examples.config import (
    SYSTEM_INSTRUCTION,
    ExampleConfig,
    build_services,
)

SAMPLE_RATE = 24000

# The colocatable trio this example pins: the same three models the
# standalone pipeline runs, with ids from ``GET /v1/models``. The wrap
# maps each to its slot on uRun's ``s2s`` pool and dials them together.
CANONICAL_STT_MODEL = "parakeet-tdt-0.6b-v3:bf16"
CANONICAL_LLM_MODEL = "qwen3.8-27b:nvfp4"
CANONICAL_TTS_MODEL = "qwen3-tts-customvoice:bf16"


def colocated_config() -> ExampleConfig:
    """Read the environment, defaulting the models to the colocatable trio.

    An explicit ``URUN_*_MODEL`` override wins — and, if uRun cannot
    colocate it, the wrap refuses and the example falls back to
    standalone, loudly.
    """
    config = ExampleConfig.from_env()
    config.chat_model = config.chat_model or CANONICAL_LLM_MODEL
    config.stt_model = config.stt_model or CANONICAL_STT_MODEL
    config.tts_model = config.tts_model or CANONICAL_TTS_MODEL
    return config


def build_pipeline(
    config: ExampleConfig,
    room_url: str,
    token: str | None,
    *,
    vad_analyzer: SileroVADAnalyzer | None = None,
):
    """Construct the voice pipeline, colocated when uRun can serve it.

    Offline-safe: no network is used — the colocated session connects
    when the pipeline runs. Returns the Daily transport, the pipeline
    worker, and the LLM context. ``vad_analyzer`` overrides the Silero
    default (the tests pass a deterministic one).
    """
    transport = DailyTransport(
        room_url,
        token,
        "uRun Bot",
        params=DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_sample_rate=SAMPLE_RATE,
        ),
    )

    llm, stt, tts = build_services(config, system_instruction=SYSTEM_INSTRUCTION)

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=vad_analyzer or SileroVADAnalyzer()),
    )

    pipeline = Pipeline(
        [
            transport.input(),  # Transport user input
            stt,  # STT — uRun realtime transcription session
            user_aggregator,  # User responses
            llm,  # LLM
            tts,  # TTS
            transport.output(),  # Transport bot output
            assistant_aggregator,  # Assistant spoken responses
        ]
    )

    # Colocate the pipeline onto one uRun speech-to-speech session —
    # before the worker is constructed (the worker runs the pipeline
    # object it was constructed with). The try/except is part of the
    # contract, and it is APP-OWNED: UrunColocated never degrades
    # silently. Any unsupported shape, model or setting raises
    # UrunColocationError BEFORE the original pipeline is touched, and
    # providing a fallback is this application's explicit
    # responsibility. On rejection `pipeline` is still the untouched
    # standalone graph, so this app logs the downgrade loudly and keeps
    # serving the same three models standalone; an app that cannot
    # tolerate the downgrade would re-raise instead — the choice stays
    # in application code, never in the library.
    try:
        pipeline = UrunColocated(pipeline)
        logger.info("Serving the pipeline colocated: one speech-to-speech session")
    except UrunColocationError as e:
        # APP-OWNED FALLBACK (this app's choice, not library behavior):
        # run the same three models standalone. Log it — this state must
        # never be silent — and keep the original pipeline.
        logger.warning(
            f"uRun colocation rejected ({e}); running the same three models standalone"
        )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
    )

    return transport, worker, context


async def main():
    config = colocated_config()
    if not config.api_key:
        print("Please set URUN_API_KEY to your uRun organization API key.", file=sys.stderr)
        sys.exit(1)

    room_url = os.environ.get("DAILY_ROOM_URL")
    if not room_url:
        print("Please set DAILY_ROOM_URL to your Daily room URL.", file=sys.stderr)
        sys.exit(1)

    token = os.environ.get("DAILY_TOKEN") or None

    transport, worker, context = build_pipeline(config, room_url, token)

    runner = WorkerRunner()

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        logger.info("Say something — the colocated session answers spoken audio only")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    await runner.add_workers(worker)
    await runner.run()


if __name__ == "__main__":
    asyncio.run(main())

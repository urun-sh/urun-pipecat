#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Foundational uRun voice bot example.

A single-file voice pipeline: Daily transport, Silero VAD, and the three
uRun services — ``UrunLLMService``, ``UrunSTTService`` (uRun's realtime
transcription session; the pipeline's local VAD drives the commits), and
``UrunTTSService`` — pointed at uRun's hosted inference endpoint, or any
other deployment through the environment variables below.

Environment variables:

- ``URUN_API_KEY`` (required) — a uRun organization API key.
- ``DAILY_ROOM_URL`` (required) — an existing Daily room URL.
- ``DAILY_TOKEN`` (optional) — a Daily meeting token.
- ``URUN_BASE_URL`` (optional) — base URL of the chat and speech lanes,
  overriding the hosted default.
- ``URUN_STT_BASE_URL`` (optional) — WebSocket base URL of the realtime
  transcription lane, overriding the hosted default.
- ``URUN_MODEL``, ``URUN_TTS_MODEL``, ``URUN_STT_MODEL`` (optional) — model
  ids from ``GET /v1/models``, overriding the service defaults.

Install the example extras (Daily transport, Silero VAD) with
``pip install "urun-pipecat[example]"`` and run with::

    python -m urun_pipecat.examples.foundational
"""

import asyncio
import os
import sys

from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.llm_service import FunctionCallParams
from pipecat.transports.daily.transport import DailyParams, DailyTransport
from pipecat.workers.runner import WorkerRunner

from urun_pipecat.examples.config import (
    SYSTEM_INSTRUCTION,
    ExampleConfig,
    build_services,
)

SAMPLE_RATE = 24000


async def get_weather(params: FunctionCallParams, city: str):
    """Get the weather for a city.

    Args:
        city: The city to get the weather for, e.g. "Paris".
    """
    await params.result_callback(f"It's sunny in {city}.")


def build_pipeline(
    config: ExampleConfig,
    room_url: str,
    token: str | None,
    *,
    vad_analyzer: SileroVADAnalyzer | None = None,
):
    """Construct the full voice pipeline. Offline-safe: no network is used.

    Returns the Daily transport, the pipeline worker, and the LLM context.
    ``vad_analyzer`` overrides the Silero default (the tests pass a
    deterministic one).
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

    context = LLMContext(tools=[get_weather])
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

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
    )

    return transport, worker, context


async def main():
    config = ExampleConfig.from_env()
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
        # Kick off the conversation.
        context.add_message(
            {"role": "user", "content": "Please introduce yourself to the user."}
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    await runner.add_workers(worker)
    await runner.run()


if __name__ == "__main__":
    asyncio.run(main())

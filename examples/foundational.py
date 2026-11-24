#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Foundational uRun voice bot example.

A single-file voice pipeline: Daily transport, Silero VAD, and the three
uRun services — ``UrunLLMService``, ``UrunSTTService`` (uRun's realtime
transcription session; the pipeline's local VAD drives the commits), and
``UrunTTSService`` — pointed at uRun's hosted inference endpoint.

STT runs over uRun's realtime transcription session, which is being
deployed on the hosted endpoint; until it lands, transcription of spoken
questions will fail.

Environment variables:

- ``URUN_API_KEY`` (required) — a uRun organization API key.
- ``DAILY_ROOM_URL`` (required) — an existing Daily room URL.
- ``DAILY_TOKEN`` (optional) — a Daily meeting token.
- ``URUN_MODEL`` (optional) — any model id from ``GET /v1/models``.
  Defaults to ``urun_pipecat.DEFAULT_URUN_MODEL``.

Run with::

    python -m examples.foundational
"""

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

from urun_pipecat import (
    DEFAULT_URUN_MODEL,
    UrunLLMService,
    UrunSTTService,
    UrunTTSService,
)

SAMPLE_RATE = 24000


async def get_weather(params: FunctionCallParams, city: str):
    """Get the weather for a city.

    Args:
        city: The city to get the weather for, e.g. "Paris".
    """
    await params.result_callback(f"It's sunny in {city}.")


def build_pipeline(room_url: str, token: str | None, api_key: str, model: str) -> tuple:
    """Construct the full voice pipeline. Offline-safe: no network is used.

    Returns the Daily transport, the pipeline worker, and the LLM context.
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

    llm = UrunLLMService(
        api_key=api_key,
        settings=UrunLLMService.Settings(
            model=model,
            system_instruction=(
                "You are a helpful assistant in a voice conversation. Your "
                "responses will be spoken aloud, so avoid emojis, bullet "
                "points, or other formatting that can't be spoken. Respond to "
                "what the user said in a creative, helpful, and brief way."
            ),
        ),
    )

    tts = UrunTTSService(api_key=api_key)

    # uRun's transcription session has no server VAD: the commits are driven
    # by the pipeline's local VAD (Silero, below).
    stt = UrunSTTService(api_key=api_key)

    context = LLMContext(tools=[get_weather])
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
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
            allow_interruptions=True,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
    )

    return transport, worker, context


async def main():
    api_key = os.environ.get("URUN_API_KEY")
    if not api_key:
        print("Please set URUN_API_KEY to your uRun organization API key.", file=sys.stderr)
        sys.exit(1)

    room_url = os.environ.get("DAILY_ROOM_URL")
    if not room_url:
        print("Please set DAILY_ROOM_URL to your Daily room URL.", file=sys.stderr)
        sys.exit(1)

    token = os.environ.get("DAILY_TOKEN") or None
    model = os.environ.get("URUN_MODEL") or DEFAULT_URUN_MODEL

    transport, worker, context = build_pipeline(room_url, token, api_key, model)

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
    import asyncio

    asyncio.run(main())

#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A uRun voice agent on Pipecat's development runner, in one file.

``UrunRealtimeVoiceService`` sits between the transport's input and output.
The uRun ``voice-agent`` session hears the user, detects the end of each
turn, calls ``get_weather`` when it needs the weather, and speaks the reply,
so the pipeline has no VAD, STT or TTS service.

Install and run, then open http://localhost:7860 and allow the microphone::

    pip install urun-pipecat "pipecat-ai[runner,webrtc]"
    export URUN_API_KEY="urun_sk_..."
    python examples/voice-agent-bot.py

Speak first: the session answers each user turn and does not greet. Talk
over a reply to interrupt it.
"""

from loguru import logger
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.realtime.events import SessionProperties
from pipecat.transports.base_transport import TransportParams
from pipecat.workers.runner import WorkerRunner

from urun_pipecat import UrunRealtimeVoiceService


async def get_weather(params: FunctionCallParams, city: str):
    """Get the current weather for a city.

    Args:
        city: The city, e.g. "Paris".
    """
    await params.result_callback({"city": city, "weather": "sunny, 21 degrees"})


async def bot(runner_args: RunnerArguments):
    """Entry point the Pipecat runner calls for each connected client."""
    transport = await create_transport(
        runner_args,
        {"webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True)},
    )

    # URUN_API_KEY is read from the environment.
    voice = UrunRealtimeVoiceService(
        settings=UrunRealtimeVoiceService.Settings(
            system_instruction="You are a friendly voice assistant. Keep replies short.",
            session_properties=SessionProperties(tools=ToolsSchema(standard_tools=[get_weather])),
        ),
    )
    voice.register_direct_function(get_weather)

    user, assistant = LLMContextAggregatorPair(LLMContext())
    pipeline = Pipeline([transport.input(), user, voice, transport.output(), assistant])
    worker = PipelineWorker(pipeline, idle_timeout_secs=runner_args.pipeline_idle_timeout_secs)
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected; speak first")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    await runner.add_workers(worker)
    await runner.run()


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()

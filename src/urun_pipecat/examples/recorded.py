#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Recorded-audio uRun voice example.

The same three-service voice pipeline as the foundational example, but
without a live room: the input WAV is spoken into the pipeline at real
time — so the local VAD hears turns, the STT session commits, the LLM
answers (with tool calls), and the TTS speech is written back as a WAV.
Because playback is paced at speaking rate, interrupting the bot with a
second utterance works exactly as it would live: the bot stops mid-answer.

This is the fastest way to try the services end to end against any
uRun-compatible deployment — including a private one, via the base URL
overrides — without a Daily room or a microphone.

The input contract is strict, because the realtime transcription session
expects it: 16-bit mono 24 kHz PCM WAV. Convert anything else first, e.g.::

    ffmpeg -i input.wav -ar 24000 -ac 1 -c:a pcm_s16le input-24k.wav

Environment variables (same set as the foundational example, minus the
Daily ones): ``URUN_API_KEY`` (required), ``URUN_BASE_URL``,
``URUN_STT_BASE_URL``, ``URUN_MODEL``, ``URUN_TTS_MODEL``,
``URUN_STT_MODEL`` (optional overrides).

The run ends on quiet, not on input exhaustion: after the recording has
been spoken in, the pipeline stays up until neither side has spoken for
``--settle-secs`` seconds (default 2), so slow deployments can still
finish their answer — and a hard failsafe ends the run if nothing ever
settles. A pipeline error (a refused key, say) ends the run at once and
raises.

Run with::

    python -m urun_pipecat.examples.recorded input-24k.wav
"""

import argparse
import asyncio
import sys
import time
import wave
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ErrorFrame,
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
    OutputAudioRawFrame,
    StartFrame,
    TranscriptionFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import (
    SpeechTimeoutUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from urun_pipecat.examples.config import SYSTEM_INSTRUCTION, ExampleConfig, build_services
from urun_pipecat.examples.foundational import get_weather

SAMPLE_RATE = 24000
# 20 ms of mono PCM16, the chunk size Pipecat transports feed downstream.
CHUNK_SAMPLES = int(SAMPLE_RATE * 0.02)

# After the last speaking activity on either side, the run waits this long
# for more conversation before ending the pipeline. Live deployments with
# slow first-token latencies may need more (``--settle-secs``).
SETTLE_SECS = 2.0
# After the local VAD reports the user stopped speaking, the turn ends this
# much later: brief thinking pauses stay inside one turn, while the next
# recorded utterance still arrives as its own turn.
USER_SPEECH_TIMEOUT_SECS = 0.6
# If nothing at all has happened this long after the recording ends — a
# deployment that never answers, a transcript that never commits — end the
# run anyway so it cannot hang forever.
END_FAILSAFE_SECS = 15.0


@dataclass
class RecordedConversation:
    """Everything the recorded run observed, for callers and tests.

    ``recorded_audio`` is the bot's speech as 24 kHz mono PCM16 — the
    unplayed remainder included when a later utterance interrupts it.
    ``assistant_thoughts`` are the model's reasoning passes, streamed as
    thought frames: shown to callers, never spoken.
    """

    recorded_audio: bytes = b""
    user_transcripts: list[str] = field(default_factory=list)
    assistant_thoughts: list[str] = field(default_factory=list)
    assistant_responses: list[str] = field(default_factory=list)


class _RecordedInputTransport(BaseInputTransport):
    """Feeds the recording into the pipeline at speaking pace, and ends the
    run once the conversation it started has gone quiet.

    The end of the recording is not the end of the run: the last utterance's
    VAD boundary commits its turn (and its answer) after the audio stops, so
    an EndFrame at feed end would tear the transcription session down
    mid-turn. Instead the transport watches the speaking activity frames that
    flow back up the pipeline and ends the run ``settle_secs`` after the last
    of them, with a failsafe deadline so a silent deployment cannot hang it.
    The first pipeline error ends the run the same way; it re-raises out of
    ``run_recorded``.

    The run is ended through the worker's ``stop_when_done()`` rather than by
    pushing an EndFrame into the pipeline: an EndFrame that does not come
    from the worker reaches the pipeline sink unobserved, and the worker that
    should stop on it never learns the pipeline finished.
    """

    _params: TransportParams

    def __init__(
        self,
        audio: bytes,
        params: TransportParams,
        *,
        settle_secs: float = SETTLE_SECS,
        transport: "RecordedAudioTransport | None" = None,
    ):
        super().__init__(params)
        self._audio = audio
        self._settle_secs = settle_secs
        self._transport = transport
        self._user_speaking = False
        self._bot_speaking = False
        self._input_done_at: float | None = None
        self._last_activity = time.monotonic()
        self._ended = False
        self._fatal_error: str | None = None

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        self.create_task(self._end_when_settled())
        if self._audio:
            self.create_task(self._feed())
        else:
            self._input_done_at = time.monotonic()

    async def _feed(self):
        for offset in range(0, len(self._audio), CHUNK_SAMPLES * 2):
            chunk = self._audio[offset : offset + CHUNK_SAMPLES * 2]
            await self.push_audio_frame(
                InputAudioRawFrame(audio=chunk, sample_rate=self.sample_rate, num_channels=1)
            )
            # Speak at real time so the VAD measures true turn boundaries.
            await asyncio.sleep(len(chunk) / (self.sample_rate * 2))
        self._input_done_at = time.monotonic()

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction != FrameDirection.UPSTREAM:
            return
        if isinstance(frame, ErrorFrame):
            # The recorded pipeline has no operator to show an error to, so
            # the first failure on any lane ends the run (see
            # _end_when_settled), and the error re-raises out of
            # run_recorded — the pipeline itself never lets a processor
            # exception escape.
            if self._fatal_error is None:
                detail = f" ({frame.exception})" if frame.exception else ""
                self._fatal_error = f"uRun pipeline error: {frame.error}{detail}"
        now = time.monotonic()
        if isinstance(frame, UserStartedSpeakingFrame):
            self._user_speaking = True
            self._last_activity = now
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._user_speaking = False
            self._last_activity = now
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            self._last_activity = now
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            self._last_activity = now

    async def _end_when_settled(self):
        while self._input_done_at is None and self._fatal_error is None:
            await asyncio.sleep(0.05)
        while not self._ended:
            now = time.monotonic()
            failed = self._fatal_error is not None
            quiet = not self._user_speaking and not self._bot_speaking
            settled = (
                self._input_done_at is not None
                and quiet
                and now - max(self._last_activity, self._input_done_at) >= self._settle_secs
            )
            overdue = (
                self._input_done_at is not None
                and now - self._input_done_at >= END_FAILSAFE_SECS
            )
            if failed or settled or overdue:
                self._ended = True
                end_run = self._transport.end_run if self._transport else None
                if end_run is None:
                    raise RuntimeError(
                        "recorded run settled with no end callback: wire the "
                        "transport to the worker's stop_when_done() (see "
                        "build_recorded_pipeline)"
                    )
                await end_run()
                return
            await asyncio.sleep(0.05)


class _RecordedOutputTransport(BaseOutputTransport):
    """Records the bot's speech, paced like a speaker so interruptions cut
    mid-answer exactly as they would live."""

    _params: TransportParams

    def __init__(self, params: TransportParams, conversation: RecordedConversation):
        super().__init__(params)
        self._conversation = conversation
        self._response_chunks: list[str] = []
        self._thought_chunks: list[str] = []

    @property
    def conversation(self) -> RecordedConversation:
        return self._conversation

    async def start(self, frame: StartFrame):
        await super().start(frame)
        # Registers the default media sender (destination None), which paces
        # audio through write_audio_frame below, clears the play queue on
        # interruption, and forwards the frames it writes to the assistant
        # aggregator after it. Without it every data frame is dropped here.
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        self._conversation.recorded_audio += frame.audio
        # Sleep for the audio's duration: the next queued chunk waits, as a
        # speaker would. A barge-in clears the queue between chunks.
        await asyncio.sleep(len(frame.audio) / (frame.sample_rate * frame.num_channels * 2))
        return True

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            return
        if isinstance(frame, TTSTextFrame):
            self._response_chunks.append(frame.text)
        elif isinstance(frame, LLMFullResponseEndFrame):
            if self._response_chunks:
                self._conversation.assistant_responses.append("".join(self._response_chunks))
            self._response_chunks = []
        elif isinstance(frame, LLMThoughtStartFrame):
            self._thought_chunks = []
        elif isinstance(frame, LLMThoughtTextFrame):
            self._thought_chunks.append(frame.text)
        elif isinstance(frame, LLMThoughtEndFrame):
            if self._thought_chunks:
                self._conversation.assistant_thoughts.append("".join(self._thought_chunks))
            self._thought_chunks = []


class _TranscriptRecorder(FrameProcessor):
    """Collects the user's final transcripts.

    The user aggregator consumes TranscriptionFrame downstream of itself, so
    the conversation keeps a copy where the frames still pass by: between
    the STT service and the aggregator.
    """

    def __init__(self, conversation: RecordedConversation):
        super().__init__()
        self._conversation = conversation

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, TranscriptionFrame):
            self._conversation.user_transcripts.append(frame.text)
        await self.push_frame(frame, direction)


class RecordedAudioTransport(BaseTransport):
    """A file-backed transport: the recording plays into the pipeline, and
    the bot's speech is recorded back instead of played."""

    def __init__(
        self,
        audio: bytes,
        params: TransportParams,
        *,
        settle_secs: float = SETTLE_SECS,
    ):
        super().__init__()
        self._audio = audio
        self._params = params
        self._settle_secs = settle_secs
        self._conversation = RecordedConversation()
        self._input: _RecordedInputTransport | None = None
        self._output: _RecordedOutputTransport | None = None
        self.end_run: Callable[[], Awaitable[None]] | None = None

    @property
    def conversation(self) -> RecordedConversation:
        return self._conversation

    @property
    def fatal_error(self) -> str | None:
        """The first pipeline error the run observed, if any."""
        return self._input._fatal_error if self._input else None

    def input(self) -> FrameProcessor:
        if not self._input:
            self._input = _RecordedInputTransport(
                self._audio, self._params, settle_secs=self._settle_secs, transport=self
            )
        return self._input

    def output(self) -> FrameProcessor:
        if not self._output:
            self._output = _RecordedOutputTransport(self._params, conversation=self._conversation)
        return self._output


def read_mono_pcm16_wav(path: Path) -> bytes:
    """Read a 16-bit mono 24 kHz PCM WAV, the realtime lane's contract.

    Anything else fails loudly with the fix, rather than silently feeding
    the wrong shape of audio into the pipeline.
    """
    with wave.open(str(path), "rb") as wav:
        channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
        if channels != 1 or width != 2 or rate != SAMPLE_RATE:
            raise ValueError(
                f"{path}: expected mono 16-bit PCM WAV at {SAMPLE_RATE} Hz, got "
                f"{channels} channel(s), {width * 8}-bit, {rate} Hz. Convert with "
                f"`ffmpeg -i {path} -ar {SAMPLE_RATE} -ac 1 -c:a pcm_s16le "
                f"{path.stem}-24k.wav`."
            )
        return wav.readframes(wav.getnframes())


def write_mono_pcm16_wav(path: Path, pcm: bytes) -> None:
    """Write raw 24 kHz mono PCM16 as a WAV file."""
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm)


def build_recorded_pipeline(
    audio: bytes,
    config: ExampleConfig,
    *,
    vad_analyzer: SileroVADAnalyzer | None = None,
    settle_secs: float = SETTLE_SECS,
):
    """Construct the recorded-audio pipeline. Offline-safe: no network.

    Returns the recorded transport, the pipeline worker, and the LLM
    context. ``vad_analyzer`` overrides the Silero default (the tests pass
    a deterministic one). ``settle_secs`` is how long the pipeline stays up
    after the last speaking activity, waiting for more conversation.
    """
    transport = RecordedAudioTransport(
        audio,
        TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_passthrough=True,
            audio_out_sample_rate=SAMPLE_RATE,
            # No trailing silence at run end: the input is a recording, so
            # there is nothing live to hold the mic open for.
            audio_out_end_silence_secs=0,
        ),
        settle_secs=settle_secs,
    )

    llm, stt, tts = build_services(config, system_instruction=SYSTEM_INSTRUCTION)

    context = LLMContext(tools=[get_weather])
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=vad_analyzer or SileroVADAnalyzer(),
            # End the user's turn on the local VAD's stop event plus this
            # much silence, instead of the default smart-turn analyzer:
            # smart turns wait to predict whether the user has finished,
            # which lets a second recorded utterance interrupt the first
            # turn's inference and shift every answer by one turn.
            user_turn_strategies=UserTurnStrategies(
                stop=[
                    SpeechTimeoutUserTurnStopStrategy(
                        user_speech_timeout=USER_SPEECH_TIMEOUT_SECS,
                    )
                ]
            ),
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),  # The recording, paced at speaking rate
            stt,  # STT — uRun realtime transcription session
            _TranscriptRecorder(transport.conversation),  # Final user transcripts
            user_aggregator,  # User responses
            llm,  # LLM
            tts,  # TTS
            transport.output(),  # Records the bot's speech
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
    # The input transport ends the run once the conversation settles; give it
    # the worker's stop_when_done() so the EndFrame travels the path the
    # worker observes (see _RecordedInputTransport's docstring).
    transport.end_run = worker.stop_when_done

    return transport, worker, context


async def run_recorded(
    audio: bytes,
    config: ExampleConfig,
    *,
    vad_analyzer: SileroVADAnalyzer | None = None,
    settle_secs: float = SETTLE_SECS,
) -> RecordedConversation:
    """Run one recorded conversation through the full voice pipeline.

    Returns what the run observed: the bot's speech, both sides of the
    conversation as text, and the model's reasoning as thought frames.
    """
    transport, worker, _ = build_recorded_pipeline(
        audio, config, vad_analyzer=vad_analyzer, settle_secs=settle_secs
    )

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await runner.run()

    if transport.fatal_error is not None:
        raise RuntimeError(transport.fatal_error)
    return transport.conversation


async def main():
    parser = argparse.ArgumentParser(
        prog="python -m urun_pipecat.examples.recorded",
        description=(
            "Run a recorded conversation through the uRun voice pipeline: the "
            "input WAV is spoken into the pipeline like a user, and the bot's "
            "reply is written back as a WAV."
        ),
    )
    parser.add_argument(
        "input_wav",
        type=Path,
        help=f"mono 16-bit {SAMPLE_RATE} Hz PCM WAV to speak into the pipeline",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("urun-bot-reply.wav"),
        help="path for the bot's speech (default: %(default)s)",
    )
    parser.add_argument(
        "--settle-secs",
        type=float,
        default=SETTLE_SECS,
        help=(
            "seconds of quiet on both sides before the run ends "
            "(default: %(default)s)"
        ),
    )
    args = parser.parse_args()

    config = ExampleConfig.from_env()
    if not config.api_key:
        print("Please set URUN_API_KEY to your uRun organization API key.", file=sys.stderr)
        raise SystemExit(1)

    audio = read_mono_pcm16_wav(args.input_wav)
    conversation = await run_recorded(audio, config, settle_secs=args.settle_secs)

    for transcript in conversation.user_transcripts:
        print(f"user: {transcript}")
    for thought in conversation.assistant_thoughts:
        print(f"think: {thought}")
    for response in conversation.assistant_responses:
        print(f"bot:  {response}")

    if not conversation.recorded_audio:
        print("The bot produced no speech.", file=sys.stderr)
        raise SystemExit(1)

    write_mono_pcm16_wav(args.output, conversation.recorded_audio)
    print(f"Bot speech written to {args.output}")


if __name__ == "__main__":
    asyncio.run(main())

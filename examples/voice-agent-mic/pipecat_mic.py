"""Talk to uRun's combined voice-agent endpoint through a Pipecat pipeline.

The pipeline is the idiomatic Pipecat shape — mic capture, the
``UrunRealtimeVoiceService`` speech-to-speech session, speaker playback —
so the library owns the realtime session: the dial, the continuous audio
including silence, the server's turn detection, and the teardown. The
application code never opens a WebSocket.

While the session runs, one status line carries its state and the
conversation renders beneath it as captions — see ``terminal_ui`` and the
example's README. Piped output gets plain, once-per-state lines instead.
"""

import argparse
import asyncio
import os
import sys
import tempfile
from contextlib import contextmanager

if __package__:
    # Shipped inside the wheel as urun_pipecat.examples.voice_agent_mic:
    # resolve the bundled picker by package name, so a stray top-level
    # `microphone` module (e.g. in the working directory) cannot shadow it.
    from .microphone import SAMPLE_RATE, MicrophoneError, MicStream, select_microphone
    from .terminal_ui import VoiceTerminal
else:
    # Run as a plain script from the example directory: the script's own
    # directory supplies the sibling module.
    from microphone import SAMPLE_RATE, MicrophoneError, MicStream, select_microphone
    from terminal_ui import VoiceTerminal
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    StartFrame,
    Frame,
    TTSTextFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

from urun_pipecat import URUN_REALTIME_URL, UrunRealtimeVoiceService

SESSION_SECONDS = 60
"""One bounded session: the pipeline ends after this many seconds."""

# Peak amplitude, of 32768, that counts as mic signal rather than silence.
MIC_SIGNAL_PEAK = 300

TRANSPORT_PARAMS = TransportParams(
    audio_in_enabled=True,
    audio_in_sample_rate=SAMPLE_RATE,
    audio_out_enabled=True,
    audio_out_sample_rate=SAMPLE_RATE,
)

# Chatter the PortAudio device probe writes to stderr while PyAudio
# initializes: ALSA naming PCM plugins it cannot open, and JACK reporting
# the server it does not find. The probe still succeeds and selects the
# default device, so none of this is an error.
_PORTAUDIO_PROBE_CHATTER = (
    "ALSA lib ",
    "Cannot connect to server socket err = ",
    "Cannot connect to server request channel",
    "JackShmReadWritePtr",
    "jack server is not running or cannot be started",
)


@contextmanager
def quiet_portaudio_probe():
    """Keep PortAudio's device-probe chatter off the console.

    ``PyAudio()`` enumerates the host's audio devices, and on Linux that
    probe prints ALSA and JACK warnings straight to stderr. The warnings are
    noise: the probe still succeeds and selects the default device. While
    the probe runs, stderr is captured; afterwards only the lines the probe
    is not known to write are replayed, so anything else still surfaces.
    Real failures keep raising as Python exceptions regardless.
    """
    if not hasattr(os, "dup2"):
        yield
        return
    captured = tempfile.TemporaryFile("w+b")
    saved = os.dup(2)
    try:
        os.dup2(captured.fileno(), 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        captured.seek(0)
        noise = captured.read().decode(errors="replace")
        captured.close()
        # Filtering and replay live in the finally: replay must happen even
        # when the probed initialization raises, so the diagnostics it
        # captured still surface alongside the exception.
        leftover = [
            line
            for line in noise.splitlines()
            if line and not line.startswith(_PORTAUDIO_PROBE_CHATTER)
        ]
        if leftover:
            os.write(2, ("\n".join(leftover) + "\n").encode())


class MicInputTransport(BaseInputTransport):
    """Input transport that captures with the Sense cheese mic picker.

    The picker captures mono PCM16 at the session's rate (``pw-record`` with
    a PipeWire source name on Linux, PortAudio elsewhere), so the audio
    reaches the session verbatim, silence included.

    ``tap``, when given, is the caption session's feed: each captured chunk
    is mirrored to it before the frame is pushed. The feed is synchronous
    and non-blocking, so a caption lane that falls behind can never slow
    the voice session's audio.
    """

    def __init__(self, mic: MicStream, params: TransportParams, tap=None):
        super().__init__(params)
        self._mic = mic
        self._tap = tap
        self._capture_task = None

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        self._capture_task = self.create_task(self._capture())

    async def _capture(self):
        try:
            async for chunk in self._mic.chunks():
                if self._tap is not None:
                    self._tap.feed(chunk)
                await self.push_audio_frame(
                    InputAudioRawFrame(chunk, self.sample_rate, 1)
                )
        except MicrophoneError as exc:
            await self.push_error(error_msg=f"Microphone capture failed: {exc}")
            # The session has nothing to hear; end it rather than idle out.
            # Queued at the worker, not pushed downstream: the pipeline is
            # still waiting for its start to settle, so a downstream EndFrame
            # would stop the transport without ending the pipeline — and the
            # mic would stay open.
            await self.pipeline_worker.queue_frame(EndFrame())

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._stop_capture()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._stop_capture()

    async def _stop_capture(self):
        if self._capture_task:
            await self.cancel_task(self._capture_task)
            self._capture_task = None
        await self._mic.stop()


class MicSpeakerTransport(BaseTransport):
    """Local transport: Sense cheese mic capture, Pipecat speaker playback."""

    def __init__(self, mic: MicStream, speaker: FrameProcessor, tap=None):
        super().__init__()
        self._input = MicInputTransport(mic, TRANSPORT_PARAMS, tap=tap)
        self._speaker = speaker

    def input(self) -> FrameProcessor:
        return self._input

    def output(self) -> FrameProcessor:
        return self._speaker


class TerminalFeedback(BaseObserver):
    """Feeds the terminal UI from the pipeline's frames, without injecting
    a processor: capture reaching the session, the first non-silent mic
    signal, the reply's playout start and end (the output transport's own
    speaking events), the agent's transcript pieces and their completion,
    and every error frame. A session that sits quiet after its start is
    then diagnosable at a glance — capture but no signal means the source
    is silent; signal but no reply means the endpoint heard nothing it
    answered.

    Speaking and its end come from the output transport's
    ``BotStartedSpeakingFrame`` / ``BotStoppedSpeakingFrame``, not from
    ``TTSAudioRawFrame`` / ``TTSStoppedFrame``: audio frames mark what the
    service has *generated* — ``TTSStoppedFrame`` arrives while chunks are
    still queued for playback — while the bot frames bracket what the
    speaker actually *plays*, so the status returns to listening only when
    the reply has audibly finished. Both frames travel the pipeline twice
    (a downstream twin from the transport and an upstream twin); only the
    first twin seen is handled — the observer dedupes by frame and sibling
    id, which also covers pipecat versions that deliver every push of a
    frame to the observer.

    The transcript's commit is separate from the playback: it finalizes on
    ``LLMFullResponseEndFrame`` — the response's text is complete there —
    whenever that comes relative to the playout's end, and the playout's
    end commits as a fallback (accumulated text, else "audio only") if the
    transcript never finalized. Only ``TTSTextFrame`` carries the agent's
    transcript here: the parent pushes an ``LLMTextFrame`` alongside every
    transcript text frame, and consuming both would double every caption.
    """

    def __init__(self, terminal: VoiceTerminal):
        super().__init__(observe_every_push=False)
        self._terminal = terminal
        self._mic_streaming = False
        self._mic_signal = False
        # Frame ids already acted on. The worker honors
        # ``observe_every_push=False`` only from newer pipecats; older ones
        # deliver every push of a frame — each hop of its journey — so the
        # observer dedupes by id itself. A frame's downstream/upstream twins
        # share ``broadcast_sibling_id``, so a speaking bracket counts once
        # whichever twin is seen first. Bounded sessions keep this small.
        self._handled: set[str] = set()

    def _first_seen(self, frame: Frame) -> bool:
        ids = {frame.id}
        sibling = getattr(frame, "broadcast_sibling_id", None)
        if sibling:
            ids.add(sibling)
        if ids & self._handled:
            return False
        self._handled |= ids
        return True

    async def on_push_frame(self, data: FramePushed):
        frame = data.frame
        if (
            isinstance(frame, InputAudioRawFrame)
            and data.direction == FrameDirection.DOWNSTREAM
        ):
            if not self._mic_streaming:
                self._mic_streaming = True
                self._terminal.on_mic_streaming()
            if not self._mic_signal:
                pcm = memoryview(frame.audio).cast("h")
                if max(map(abs, pcm), default=0) >= MIC_SIGNAL_PEAK:
                    self._mic_signal = True
                    self._terminal.on_mic_signal()
        elif isinstance(frame, BotStartedSpeakingFrame):
            if self._first_seen(frame):
                self._terminal.on_agent_reply()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            if self._first_seen(frame):
                self._terminal.on_agent_playout_ended()
        elif isinstance(frame, TTSTextFrame):
            if self._first_seen(frame):
                self._terminal.on_agent_text(frame.text)
        elif isinstance(frame, LLMFullResponseEndFrame):
            if self._first_seen(frame):
                self._terminal.on_agent_transcript_final()
        elif isinstance(frame, ErrorFrame):
            self._terminal.error(frame.error)


def build_pipeline(
    mic: MicStream,
    speaker: FrameProcessor,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    tap=None,
    on_session_event=None,
) -> Pipeline:
    """The voice-agent pipeline: mic capture, the service, speaker playback.

    ``api_key`` and ``base_url`` default to the uRun key environment and the
    hosted voice-agent endpoint; the overrides exist so tests can target a
    local fake of the endpoint. ``tap`` mirrors captured chunks to the
    caption session (``None`` with ``--no-captions``); ``on_session_event``
    receives the voice session's queued/ready/failed status.
    """
    transport = MicSpeakerTransport(mic, speaker, tap=tap)
    service = UrunRealtimeVoiceService(
        model="voice-agent",
        api_key=api_key,
        base_url=base_url or URUN_REALTIME_URL,
        session_events=on_session_event,
    )
    return Pipeline([transport.input(), service, transport.output()])


async def run_session(
    mic: MicStream,
    speaker: FrameProcessor,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    terminal: VoiceTerminal | None = None,
    captions=None,
    session_seconds: float = SESSION_SECONDS,
):
    """Run one bounded session over the built pipeline until it ends.

    The same wiring ``main()`` uses, parameterized so tests can drive the
    real transport, the real service, and the bounded end with a synthetic
    mic, a local endpoint, and an in-memory speaker. ``terminal`` receives
    the session's states and captions (one is created for stdout when not
    given); ``captions``, when given, is the transcription
    session's feed: started fire-and-forget, fed by the capture transport,
    and stopped with a bounded teardown at the session's end.
    """
    if terminal is None:
        terminal = VoiceTerminal()
    worker = PipelineWorker(
        build_pipeline(
            mic,
            speaker,
            api_key=api_key,
            base_url=base_url,
            tap=captions,
            on_session_event=terminal.on_session_event,
        ),
        params=PipelineParams(
            audio_in_sample_rate=SAMPLE_RATE, audio_out_sample_rate=SAMPLE_RATE
        ),
    )
    worker.add_observer(TerminalFeedback(terminal))
    if captions is not None:
        # Fire-and-forget: the caption session dials and configures on its
        # own, so a slow or unresponsive STT endpoint never delays the
        # voice session's readiness or its replies.
        await captions.start()
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    ended: list[str] = []

    async def end_session():
        await asyncio.sleep(session_seconds)
        reason = f"{session_seconds:g}s limit reached, ending"
        ended.append(reason)
        terminal.on_session_ended(reason)
        await worker.queue_frame(EndFrame())

    bounded = asyncio.create_task(end_session())
    try:
        await runner.run()
    finally:
        bounded.cancel()
        if captions is not None:
            await captions.stop()
        if not ended:
            # A capture failure or dropped session can end the pipeline
            # before the timer: close the status out rather than leave it
            # live.
            terminal.on_session_ended("ended")


def _drop_caption_lane_logs(record) -> bool:
    """Quiet-mode sink filter: keep voice diagnostics, drop the caption
    lane's STT chatter.

    Every record the caption lane's transcription session and its
    pipeline worker emit names STT — its service, its refusals, its
    retries, its drains — and the lane reports what a user needs through
    the terminal's own caption notice instead. A repeating reconnect
    failure would otherwise interleave with the redraw and garble the
    live region. The voice session's records never mention STT, so its
    errors keep printing here.
    """
    return "STT" not in record["message"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", help="Skip picker with a PipeWire node name or portable device")
    parser.add_argument("--check-mic", action="store_true", help="Test capture without inference")
    parser.add_argument(
        "--no-captions",
        action="store_true",
        help="Voice only: skip the caption session entirely (latency baseline)",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Show Pipecat and session logs (quiet by default)"
    )
    args = parser.parse_args()
    if not args.debug:
        # Quiet by default: the terminal carries the session's state, and
        # Pipecat's per-frame logging would garble the live status line.
        # The caption lane's own STT diagnostics (dial retries, refusals,
        # drains) would do the same, and the lane reports what matters
        # through the terminal itself; the voice session's records never
        # mention STT, so they keep reaching the console. --debug restores
        # the full log stream, caption lane included.
        from loguru import logger

        logger.remove()
        logger.add(sys.stderr, level="WARNING", filter=_drop_caption_lane_logs)
    device = args.device or (select_microphone() if sys.stdin.isatty() else "auto")
    print(f"Microphone source: {device}")
    mic = MicStream(device)

    async def main_async():
        await mic.start()
        try:
            if args.check_mic:
                print("Speak for two seconds.", flush=True)
                samples = peak = 0
                async for chunk in mic.chunks():
                    pcm = memoryview(chunk).cast("h")
                    peak = max(peak, max(map(abs, pcm)))
                    samples += len(pcm)
                    if samples >= 2 * SAMPLE_RATE:
                        print(f"Captured {samples} samples; peak {peak}/32768. No URUN session opened.")
                        return
            # Speaker playback is Pipecat's local audio output; imported here
            # so the keyless check runs without it. Its PyAudio construction
            # probes the host's devices; the probe's ALSA/JACK chatter is
            # noise, not an error, so it stays off the console.
            from pipecat.transports.local.audio import (
                LocalAudioTransport,
                LocalAudioTransportParams,
            )

            with quiet_portaudio_probe():
                speaker = LocalAudioTransport(
                    LocalAudioTransportParams(audio_out_enabled=True)
                )
            terminal = VoiceTerminal()
            captions = None
            if not args.no_captions:
                # The caption session is a second inference session; the
                # voice-only baseline constructs none of it — no service,
                # no dial, no audio fan-out.
                if __package__:
                    from .captions import build_captions
                else:
                    from captions import build_captions

                captions = build_captions(
                    on_event=terminal.on_user_caption,
                    on_error=terminal.on_caption_error,
                )
            await run_session(mic, speaker.output(), terminal=terminal, captions=captions)
        finally:
            await mic.stop()

    asyncio.run(main_async())


if __name__ == "__main__":
    main()

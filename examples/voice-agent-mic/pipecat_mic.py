"""Talk to uRun's combined voice-agent endpoint through a Pipecat pipeline.

The pipeline is the idiomatic Pipecat shape — mic capture, the
``UrunRealtimeVoiceService`` speech-to-speech session, speaker playback —
so the library owns the realtime session: the dial, the continuous audio
including silence, the server's turn detection, and the teardown. The
application code never opens a WebSocket.

While the session runs, one concise line marks each milestone, so a quiet
minute is diagnosable at a glance:

- ``mic: streaming`` — capture is reaching the session (silence included).
- ``mic: signal`` — the first non-silent mic audio.
- ``agent: reply`` — the first frame of the agent's reply, about to play.
- ``session: <N>s limit reached, ending`` — the bounded session's end.
- ``error: ...`` — anything the pipeline reports, verbatim.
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
else:
    # Run as a plain script from the example directory: the script's own
    # directory supplies the sibling module.
    from microphone import SAMPLE_RATE, MicrophoneError, MicStream, select_microphone
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    InputAudioRawFrame,
    StartFrame,
    TTSAudioRawFrame,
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
    """

    def __init__(self, mic: MicStream, params: TransportParams):
        super().__init__(params)
        self._mic = mic
        self._capture_task = None

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        self._capture_task = self.create_task(self._capture())

    async def _capture(self):
        try:
            async for chunk in self._mic.chunks():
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

    def __init__(self, mic: MicStream, speaker: FrameProcessor):
        super().__init__()
        self._input = MicInputTransport(mic, TRANSPORT_PARAMS)
        self._speaker = speaker

    def input(self) -> FrameProcessor:
        return self._input

    def output(self) -> FrameProcessor:
        return self._speaker


class SessionFeedback(BaseObserver):
    """One concise console line per session milestone.

    Observes the pipeline's frames without injecting a processor: the first
    mic audio that reaches the session, the first non-silent mic signal, the
    agent's first reply frame, and every error frame. A session that sits
    quiet after its start is then diagnosable at a glance — capture but no
    signal means the source is silent; signal but no reply means the
    endpoint heard nothing it answered.
    """

    def __init__(self):
        super().__init__(observe_every_push=False)
        self._mic_streaming = False
        self._mic_signal = False
        self._agent_replied = False

    async def on_push_frame(self, data: FramePushed):
        frame = data.frame
        if (
            isinstance(frame, InputAudioRawFrame)
            and data.direction == FrameDirection.DOWNSTREAM
        ):
            pcm = memoryview(frame.audio).cast("h")
            if not self._mic_streaming:
                self._mic_streaming = True
                print("mic: streaming", flush=True)
            if not self._mic_signal and max(map(abs, pcm), default=0) >= MIC_SIGNAL_PEAK:
                self._mic_signal = True
                print("mic: signal", flush=True)
        elif isinstance(frame, TTSAudioRawFrame) and not self._agent_replied:
            self._agent_replied = True
            print("agent: reply", flush=True)
        elif isinstance(frame, ErrorFrame):
            print(f"error: {frame.error}", flush=True)


def build_pipeline(
    mic: MicStream,
    speaker: FrameProcessor,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
) -> Pipeline:
    """The voice-agent pipeline: mic capture, the service, speaker playback.

    ``api_key`` and ``base_url`` default to the uRun key environment and the
    hosted voice-agent endpoint; the overrides exist so tests can target a
    local fake of the endpoint.
    """
    transport = MicSpeakerTransport(mic, speaker)
    service = UrunRealtimeVoiceService(
        model="voice-agent",
        api_key=api_key,
        base_url=base_url or URUN_REALTIME_URL,
    )
    return Pipeline([transport.input(), service, transport.output()])


async def run_session(
    mic: MicStream,
    speaker: FrameProcessor,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    session_seconds: float = SESSION_SECONDS,
):
    """Run one bounded session over the built pipeline until it ends.

    The same wiring ``main()`` uses, parameterized so tests can drive the
    real transport, the real service, and the bounded end with a synthetic
    mic, a local endpoint, and an in-memory speaker.
    """
    worker = PipelineWorker(
        build_pipeline(mic, speaker, api_key=api_key, base_url=base_url),
        params=PipelineParams(
            audio_in_sample_rate=SAMPLE_RATE, audio_out_sample_rate=SAMPLE_RATE
        ),
    )
    worker.add_observer(SessionFeedback())
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    async def end_session():
        await asyncio.sleep(session_seconds)
        print(f"session: {session_seconds:g}s limit reached, ending", flush=True)
        await worker.queue_frame(EndFrame())

    bounded = asyncio.create_task(end_session())
    try:
        await runner.run()
    finally:
        bounded.cancel()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", help="Skip picker with a PipeWire node name or portable device")
    parser.add_argument("--check-mic", action="store_true", help="Test capture without inference")
    args = parser.parse_args()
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
            await run_session(mic, speaker.output())
        finally:
            await mic.stop()

    asyncio.run(main_async())


if __name__ == "__main__":
    main()

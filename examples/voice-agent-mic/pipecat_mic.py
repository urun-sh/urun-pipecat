"""Talk to uRun's combined voice-agent endpoint through a Pipecat pipeline.

The pipeline is the idiomatic Pipecat shape — mic capture, the
``UrunRealtimeVoiceService`` speech-to-speech session, speaker playback —
so the library owns the realtime session: the dial, the continuous audio
including silence, the server's turn detection, and the teardown. The
application code never opens a WebSocket.
"""

import argparse
import asyncio
import sys

from microphone import SAMPLE_RATE, MicrophoneError, MicStream, select_microphone
from pipecat.frames.frames import CancelFrame, EndFrame, InputAudioRawFrame, StartFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

from urun_pipecat import UrunRealtimeVoiceService

SESSION_SECONDS = 60
"""One bounded session: the pipeline ends after this many seconds."""

TRANSPORT_PARAMS = TransportParams(
    audio_in_enabled=True,
    audio_in_sample_rate=SAMPLE_RATE,
    audio_out_enabled=True,
    audio_out_sample_rate=SAMPLE_RATE,
)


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


def build_pipeline(mic: MicStream, speaker: FrameProcessor) -> Pipeline:
    """The voice-agent pipeline: mic capture, the service, speaker playback."""
    transport = MicSpeakerTransport(mic, speaker)
    return Pipeline(
        [
            transport.input(),
            UrunRealtimeVoiceService(model="voice-agent"),
            transport.output(),
        ]
    )


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", help="Skip picker with a PipeWire node name or portable device")
    parser.add_argument("--check-mic", action="store_true", help="Test capture without inference")
    args = parser.parse_args()
    device = args.device or (select_microphone() if sys.stdin.isatty() else "auto")
    print(f"Microphone source: {device}")
    mic = MicStream(device)
    try:
        await mic.start()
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

        # Speaker playback is Pipecat's local audio output; imported here so
        # the keyless check runs without it.
        from pipecat.transports.local.audio import (
            LocalAudioTransport,
            LocalAudioTransportParams,
        )

        speaker = LocalAudioTransport(LocalAudioTransportParams(audio_out_enabled=True))
        worker = PipelineWorker(
            build_pipeline(mic, speaker.output()),
            params=PipelineParams(
                audio_in_sample_rate=SAMPLE_RATE, audio_out_sample_rate=SAMPLE_RATE
            ),
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)

        async def end_session():
            await asyncio.sleep(SESSION_SECONDS)
            await worker.queue_frame(EndFrame())

        bounded = asyncio.create_task(end_session())
        try:
            await runner.run()
        finally:
            bounded.cancel()
    finally:
        await mic.stop()


if __name__ == "__main__":
    asyncio.run(main())

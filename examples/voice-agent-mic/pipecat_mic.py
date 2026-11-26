# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "pipecat-ai==1.12.0", "PyAudio==0.2.14", "aiohttp==3.14.4",
#   "sounddevice>=0.5; sys_platform != 'linux'",
# ]
# ///
import argparse
import asyncio
import sys

from microphone import MicStream, select_microphone
from pipecat.frames.frames import OutputAudioRawFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.workers.runner import WorkerRunner
from voice import RATE, race, talk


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
                if samples >= 2 * RATE:
                    print(f"Captured {samples} samples; peak {peak}/32768. No URUN session opened.")
                    return
        from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams

        speaker = LocalAudioTransport(LocalAudioTransportParams(audio_out_enabled=True))
        worker = PipelineWorker(
            Pipeline([speaker.output()]), params=PipelineParams(audio_out_sample_rate=RATE)
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)

        async def play(pcm):
            await worker.queue_frame(OutputAudioRawFrame(pcm, RATE, 1))

        async def session():
            try:
                await talk(mic.chunks(), play)
            finally:
                await worker.cancel()

        await race(runner.run(), session())
    finally:
        await mic.stop()


if __name__ == "__main__":
    asyncio.run(main())

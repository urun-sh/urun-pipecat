#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Speaker playback for the voice-agent mic example.

Pipecat's own local output transport is built on PyAudio, whose Linux
distribution compiles against the system PortAudio headers — a manual
`portaudio19-dev` / `brew install portaudio` step before the example can
even install. The example plays through the same pair of backends its
capture already uses instead:

- **Linux** — `pw-play`, from the PipeWire command-line tools (`pipewire-bin`),
  the same package that provides `pw-record` for the mic, fed raw PCM on
  stdin.
- **macOS and Windows** — `sounddevice`, whose wheels bundle PortAudio, so
  nothing extra to install.

The class is a Pipecat `BaseOutputTransport`, so the pipeline keeps its
whole output path — resampling to the session rate, chunked writes,
interruption handling, and the bot-speaking frames the terminal UI tracks —
and only the device write is implemented here.
"""

import asyncio
import sys
from concurrent.futures import ThreadPoolExecutor

from pipecat.frames.frames import OutputAudioRawFrame, StartFrame
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams

USE_PIPEWIRE = sys.platform.startswith("linux")

# The audio the speaker holds in flight: asyncio's write buffer and the
# kernel pipe (see `_PLAYOUT_PIPE_BYTES`) together should stay near one
# sound second, or the playout status runs ahead of what the listener hears.
_PLAYOUT_BUFFER_BYTES = 4800
# The pw-play pipe's kernel buffer defaults to 64 KiB — over a second of
# audio at 24 kHz mono PCM16 — which would sit written-but-unheard between
# the pipeline and the speaker. Shrink it to match the asyncio buffer.
_PLAYOUT_PIPE_BYTES = 4800


class SpeakerError(RuntimeError):
    pass


def _portable_audio():
    """sounddevice bundles PortAudio in its macOS and Windows wheels."""
    try:
        import sounddevice

        return sounddevice
    except Exception as exc:  # Import also initializes PortAudio and can fail on device access.
        raise SpeakerError(
            f"Speaker support could not load: {exc}. Install sounddevice>=0.5."
        ) from exc


class SpeakerOutput(BaseOutputTransport):
    """Plays the pipeline's output audio through the system's speakers.

    Output frames arrive resampled and chunked by the base transport; this
    class only writes them to the device, blocking until the device takes
    the audio so the write pace is the playback pace.
    """

    def __init__(self) -> None:
        super().__init__(TransportParams(audio_out_enabled=True))
        self._stream = None
        self._process = None
        # sounddevice writes block; they must not block the event loop.
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._closing = False

    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        if USE_PIPEWIRE:
            self._process = await asyncio.create_subprocess_exec(
                "pw-play",
                "--raw",
                "--rate",
                str(self.sample_rate),
                "--channels",
                "1",
                "--format",
                "s16",
                "-",
                stdin=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            self._process.stdin.transport.set_write_buffer_limits(
                high=_PLAYOUT_BUFFER_BYTES
            )
            import fcntl

            pipe = self._process.stdin.transport.get_extra_info("pipe")
            fcntl.fcntl(pipe.fileno(), fcntl.F_SETPIPE_SZ, _PLAYOUT_PIPE_BYTES)
            return
        sd = _portable_audio()
        try:
            # The default output device's host API decides whether the stream
            # needs WASAPI's format conversion (the device may not accept the
            # session's rate natively).
            host = sd.query_hostapis(sd.query_devices(kind="output")["hostapi"])["name"]
            settings = (
                sd.WasapiSettings(auto_convert=True) if host == "Windows WASAPI" else None
            )
            self._stream = sd.RawOutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                extra_settings=settings,
            )
        except Exception as exc:
            raise SpeakerError(f"Speaker could not start: {exc}") from exc

    async def start(self, frame: StartFrame):
        await super().start(frame)
        if self._stream is not None:
            self._stream.start()
        await self.set_transport_ready(frame)

    async def cleanup(self):
        try:
            await super().cleanup()
            self._closing = True
            if self._stream is not None:
                self._stream.close()
                self._stream = None
            if self._process is not None and self._process.returncode is None:
                # Closing stdin lets pw-play drain what it already holds and
                # exit; a speaker that never drains gets killed.
                self._process.stdin.close()
                try:
                    await asyncio.wait_for(self._process.wait(), timeout=1.0)
                except TimeoutError:
                    self._process.terminate()
                    try:
                        await asyncio.wait_for(self._process.wait(), timeout=1.0)
                    except TimeoutError:
                        self._process.kill()
                        await self._process.wait()
                self._process = None
        finally:
            self._executor.shutdown(wait=False)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        if self._closing or not frame.audio:
            return True
        if self._process is not None:
            self._process.stdin.write(frame.audio)
            # drain() is the pacing: it blocks while pw-play has not taken
            # the audio, so the write speed is the playback speed.
            await self._process.stdin.drain()
        else:
            await self.get_event_loop().run_in_executor(
                self._executor, self._stream.write, frame.audio
            )
        return True

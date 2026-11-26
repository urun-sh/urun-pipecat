"""Microphone code adapted from the Apache-2.0 Sense SDK cheese demo.
The classifier and display are omitted; see LICENSE-sense-sdk."""

import asyncio
import json
import subprocess
import sys

SAMPLE_RATE = 24000
BLOCKSIZE = 960
USE_PIPEWIRE = sys.platform.startswith("linux")


class MicrophoneError(RuntimeError):
    pass


def portable_audio():
    """PortAudio is bundled with sounddevice's macOS and Windows wheels."""
    try:
        import sounddevice

        return sounddevice
    except Exception as exc:  # Import also initializes PortAudio and can fail on device access.
        raise MicrophoneError(
            f'Microphone support could not load: {exc}. Install sounddevice>=0.5.'
        ) from exc


def mic_permission_hint():
    """Some platforms, such as macOS, require per-app permission for
    microphone use but surface a denial as a generic capture-start error,
    so name the likely fix when starting capture fails on one of them."""
    if sys.platform != "darwin":
        return ""
    return (
        " Also allow microphone access for your terminal app: "
        "System Settings → Privacy & Security → Microphone, then restart the terminal."
    )


class MicStream:
    """Capture mono PCM16 at 24 kHz; platform code stays out of the Sense demo."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.process = None
        self.stream = None
        self.queue = asyncio.Queue()

    async def start(self) -> None:
        if not USE_PIPEWIRE:
            sd = portable_audio()
            device = (
                None
                if self.device == "auto"
                else int(self.device)
                if self.device.isdecimal()
                else self.device
            )
            loop = asyncio.get_running_loop()

            def on_audio(data, frames, timing, status):
                # PortAudio owns the buffer and calls from another thread: copy it.
                item = (
                    MicrophoneError(f"Microphone capture failed: {status}")
                    if status
                    else bytes(data)
                )
                loop.call_soon_threadsafe(self.queue.put_nowait, item)

            def on_finished():
                # The finished callback must return None (cffi void): returning
                # call_soon_threadsafe's handle makes PortAudio print
                # "callback with the return type 'void' must return None".
                loop.call_soon_threadsafe(self.queue.put_nowait, None)

            try:
                host = sd.query_hostapis(sd.query_devices(device, "input")["hostapi"])["name"]
                settings = (
                    sd.WasapiSettings(auto_convert=True) if host == "Windows WASAPI" else None
                )
                self.stream = sd.RawInputStream(
                    device=device,
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="int16",
                    blocksize=BLOCKSIZE,
                    extra_settings=settings,
                    callback=on_audio,
                    finished_callback=on_finished,
                )
                self.stream.start()
            except (sd.PortAudioError, ValueError) as exc:
                raise MicrophoneError(
                    f"Microphone could not start: {exc}{mic_permission_hint()}"
                ) from exc
            return
        try:
            self.process = await asyncio.create_subprocess_exec(
                "pw-record",
                "--target",
                self.device,
                "--raw",
                "--rate",
                str(SAMPLE_RATE),
                "--channels",
                "1",
                "--format",
                "s16",
                "-",
                stdout=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            raise MicrophoneError(f"Microphone could not start: {exc}") from exc

    async def chunks(self):
        while True:
            try:
                chunk = await asyncio.wait_for(
                    self.process.stdout.readexactly(BLOCKSIZE * 2)
                    if USE_PIPEWIRE
                    else self.queue.get(),
                    timeout=5.0,
                )
            except TimeoutError as exc:
                raise MicrophoneError(
                    "Mic delivered no audio for 5s; try --device with another source."
                ) from exc
            except asyncio.IncompleteReadError as exc:
                raise MicrophoneError("Microphone stopped; check the selected source.") from exc
            if chunk is None:
                raise MicrophoneError("Microphone stopped; check the selected source.")
            if isinstance(chunk, MicrophoneError):
                raise chunk
            yield chunk

    async def stop(self) -> None:
        if self.stream is not None:
            self.stream.close()
        if self.process is not None and self.process.returncode is None:
            self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), timeout=1.0)
            except TimeoutError:
                self.process.kill()
                await self.process.wait()


def select_microphone() -> str:
    choices = [("auto", "System default")]
    if USE_PIPEWIRE:
        result = subprocess.run(["pw-dump"], capture_output=True, text=True, check=True, timeout=5)
        # Skip unnamed sources; they cannot be selected as devices.
        sources = [
            props
            for node in json.loads(result.stdout)
            if (props := node.get("info", {}).get("props", {})).get("media.class") == "Audio/Source"
            and "node.name" in props
        ]
        sources.sort(key=lambda p: p.get("node.description", p["node.name"]))
        choices.extend((p["node.name"], p.get("node.description", p["node.name"])) for p in sources)
    else:
        sd = portable_audio()
        try:
            choices.extend(
                (str(i), d["name"])
                for i, d in enumerate(sd.query_devices())
                if d["max_input_channels"]
            )
        except sd.PortAudioError as exc:
            raise MicrophoneError(f"Microphone setup failed: {exc}") from exc
    print("\nSelect microphone (listed devices may be asleep):")
    for i, (_, label) in enumerate(choices):
        print(f"  {i}. {label}" + (" [default]" if i == 0 else ""))
    while True:
        answer = input("Microphone [0] (q to quit): ").strip()
        if answer.lower() == "q":
            raise SystemExit(0)
        if not answer:
            return choices[0][0]
        if answer.isdecimal() and int(answer) < len(choices):
            return choices[int(answer)][0]
        print(f"Choose a number from 0 to {len(choices) - 1}.")

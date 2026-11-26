# Talk to uRun's combined voice-agent endpoint

A Pipecat pipeline that captures your microphone, opens one speech-to-speech
session with the combined `voice-agent` endpoint, and plays the agent's
speech through your speakers:

```python
pipeline = Pipeline(
    [
        transport.input(),
        UrunRealtimeVoiceService(model="voice-agent"),
        transport.output(),
    ]
)
```

The library owns the realtime session — the dial, the continuous audio
including silence, the server's turn detection, and the teardown — so the
application code never opens a WebSocket.

## Run it

The example imports the provider from the installed `urun_pipecat` package,
so run it from a checkout with the package installed, from the repository
root:

```sh
uv venv --clear .venv
uv pip install --python .venv/bin/python -e ".[example]" pyaudio sounddevice
.venv/bin/python examples/voice-agent-mic/pipecat_mic.py --check-mic
```

From the example directory instead, use `../../.venv/bin/python`. On Linux
install `pipewire-bin` for `pw-dump` and `pw-record`, plus PortAudio headers
for the PyAudio speaker (`portaudio19-dev build-essential` on Ubuntu;
`brew install portaudio` on macOS).

## The keyless check

`--check-mic` tests capture without inference: pick the headset by
description (Enter uses the system default, `q` quits), speak for two
seconds, and the script prints the peak level and the number of samples
captured. It opens no URUN session and needs no key.

## The conversation

For a conversation, export `URUN_API_KEY`, wear headphones, and omit
`--check-mic`. Speak after the session connects and pause when you are done
— the endpoint does its own turn detection, so the pipeline just sends
whatever the mic captures. This connects to the production `voice-agent`
realtime endpoint once for up to 60 seconds; unlike the Daily room examples
it needs no room. Pass `--device NODE_NAME` on Linux to select a persistent
PipeWire source without the menu. Noninteractive runs default to `auto`.

Microphone selection and capture are adapted from the [Sense SDK cheese
demo](https://github.com/urun-sh/sense-sdk/blob/main/examples/python/cheese_demo.py).
Pipecat handles speaker playback.

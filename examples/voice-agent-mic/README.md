# Talk to uRun's combined voice-agent endpoint

From this directory run `uv run --python 3.12 pipecat_mic.py --check-mic` on the machine with the microphone. Choose the headset by description; Enter uses the system default, `q` quits. The two-second check does not need a key. On Linux install `pipewire-bin` for `pw-dump` and `pw-record`, plus PortAudio headers for the PyAudio speaker (`portaudio19-dev build-essential` on Ubuntu; `brew install portaudio` on macOS).

For a conversation, export `URUN_API_KEY`, wear headphones, and omit `--check-mic`. Speak after “Ready”. This connects to the production `voice-agent` realtime endpoint once for up to 60 seconds; unlike the Daily room examples it needs no room. Pass `--device NODE_NAME` on Linux to select a persistent PipeWire source without the menu. Noninteractive runs default to `auto`.

Microphone selection and capture are adapted from the [Sense SDK cheese demo](https://github.com/urun-sh/sense-sdk/blob/2e20a5f/examples/python/cheese_demo.py); its Apache license is included here. Pipecat handles speaker playback.

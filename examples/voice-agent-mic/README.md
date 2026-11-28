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

Install the package with the `mic` extra and run the example as a module:

```sh
pip install "urun-pipecat[mic]"
python -m urun_pipecat.examples.mic --check-mic
```

The `mic` extra installs PyAudio (Pipecat's local speaker transport),
sounddevice, whose macOS and Windows wheels bundle PortAudio, and the ONNX
runtime the captions' Silero VAD runs on. From a checkout instead, install
the package editable and run the script:

```sh
uv venv --clear .venv
uv pip install --python .venv/bin/python -e ".[mic]"
.venv/bin/python examples/voice-agent-mic/pipecat_mic.py --check-mic
```

From the example directory instead, use `../../.venv/bin/python`.

## Platform prerequisites

Microphone capture runs through PipeWire on Linux and PortAudio elsewhere:

- **Linux** — install the PipeWire command-line tools (`pipewire-bin` on
  Ubuntu, providing `pw-dump` and `pw-record`), plus the PortAudio
  development headers for the PyAudio speaker
  (`portaudio19-dev build-essential`).
- **macOS** — install PortAudio (`brew install portaudio`), and allow
  microphone access for your terminal app (System Settings → Privacy &
  Security → Microphone, then restart the terminal) if capture fails.
- **Windows** — sounddevice's wheel bundles PortAudio; nothing extra.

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

## The terminal

The session renders in the terminal as a scrolling transcript under one
status line, replaced in place as the session moves:

```
●  Ready — speak now        the session is configured and capture is streaming
◌  Waiting for voice capacity…   the dial is queued at the endpoint
●  Listening…               your mic signal is reaching the session
◖  Agent replying           the agent's reply is playing
○  Session ended            the bounded session is over
```

"Ready" means both sides: the backend session configured *and* the mic
streaming. Below the status line, what was said appears as captions:

- **User captions are on by default.** What you say appears as a grey line
  that replaces itself in place while you speak, then commits as a normal
  line when the transcription finalizes. They come from a **second
  inference session** — see the cost note below. If the transcription
  endpoint refuses the session — a payment/quota `402`, an auth `401` —
  captions disable on the first refusal: one short notice explains it, the
  voice session continues untouched, and nothing retries.
- **If the transcription endpoint falls behind real time** — slower than
  you speak for long enough — the caption lane drops mic chunks instead
  of banking them: one notice reports the shortfall, captions catch up
  when the endpoint does, and no more than about ten seconds of audio is
  ever queued between the capture and the endpoint.
- **The agent's text appears when the endpoint sends a transcript.** uRun's
  endpoint may deliver it streamed or as one final block; both display. If
  a reply carries no transcript at all, the turn shows "audio only" rather
  than a fabricated transcript. A turn's line commits when the reply has
  finished *playing* — the status tracks the speaker, not the network, so
  "Agent replying" lasts exactly as long as audio is audible and the
  transcript never closes the turn while the reply is still playing.
- Errors from the pipeline print verbatim as they arrive.

`--no-captions` is the **voice-only latency baseline**: it skips the
caption session entirely — no STT service is constructed, no second
connection is dialed, and no captured audio is mirrored to it. The voice
session, its readiness, the agent's transcript, and the speaker playback
are unaffected; only the user captions are gone.

**Cost note:** with captions on, the example runs two inference sessions
over the same capture — the `voice-agent` speech-to-speech session, plus a
realtime transcription session (the package's default STT model) for your
captions. Your microphone audio is therefore sent twice, and both sessions
bill their own usage; `--no-captions` runs the single voice session.

## Logs and piped output

Logs are quiet by default: the terminal carries the session's state, so
Pipecat's per-frame logging stays off — including the caption lane's own
STT diagnostics, which would otherwise interleave with the redraw; the
lane reports what matters through its caption notice instead. The voice
session's diagnostics still reach the console. Pass `--debug` to restore
the full log stream, caption lane included (expect it to interleave with
the live status line).

On a terminal every line the UI draws — status, captions, notes — is
truncated to the terminal's width, so the redraw stays exact on any
window size; long turns end with an ellipsis rather than wrapping.

When stdout is not a terminal, the same session renders as plain lines
with no escape sequences, so scripts and logs stay readable:

```
session: ready                          the session configured, capture streaming
mic: streaming                          capture is reaching the session
mic: signal                             first non-silent mic audio
you: What is two plus three?            your caption, finalized
agent: reply                            the agent's first reply, about to play
agent: Five.                            the agent's transcript, at the turn's end
session: 60s limit reached, ending      the bounded session's end
error: ...                              anything the pipeline reports, verbatim
```

Signal with no reply means the endpoint heard nothing it answered;
streaming with no signal means the source is silent. Interim captions are
not printed when piped (they are replaced in place on a terminal);
finalized captions and agent turns print whole. Errors that would end a
session silently — a refused dial, a server error event — print here.

Microphone selection and capture are adapted from the [Sense SDK cheese
demo](https://github.com/urun-sh/sense-sdk/blob/main/examples/python/cheese_demo.py).
Pipecat handles speaker playback. On Linux, PyAudio's device probe prints
ALSA and JACK warnings while the speaker initializes; the example keeps
that known probe chatter off the console and replays anything else.

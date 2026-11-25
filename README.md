# urun-pipecat

[uRun](https://urun.sh) LLM service for [Pipecat](https://pipecat.ai) — build
voice agents and pipelines on uRun's OpenAI-compatible inference endpoint.

`UrunLLMService` extends Pipecat's `OpenAILLMService` to work with
`https://inference.urun.sh/v1`:

- **OpenAI-compatible chat completions** — streaming, tools, structured
  output, all through the endpoint's `/v1/chat/completions` lane.
- **Reasoning as thought frames** — reasoning-capable uRun models stream
  reasoning on the delta's `reasoning_content` field (never inside
  `content`). The service maps it to `LLMThoughtStartFrame` /
  `LLMThoughtTextFrame` / `LLMThoughtEndFrame`, so reasoning is available to
  observers and logging without being sent to TTS.
- **Loud authentication** — a uRun API key is required at construction
  (argument or `URUN_API_KEY`); a missing key fails immediately, not on the
  first request.

`UrunTTSService` is a thin wrapper over Pipecat's `OpenAITTSService` for
uRun's `/v1/audio/speech` lane (24 kHz mono PCM16): the same defaults
(endpoint, API-key handling, `qwen3-tts-customvoice:bf16`, voice "Ryan",
24 kHz) and any voice string — uRun validates voices server-side against
the model's published list and answers a `400` naming the accepted set, so
the client does not duplicate the list.

```python
from urun_pipecat import UrunTTSService

tts = UrunTTSService()  # uses URUN_API_KEY from the environment
```

`UrunSTTService` extends Pipecat's `OpenAIRealtimeSTTService` for uRun's
realtime transcription session (`wss://inference.urun.sh/v1/realtime`):
streaming interim and final transcript frames, the same loud API-key
handling, and the default model `nemotron-3.5-asr:fp16`. uRun binds the
session to its model at WebSocket upgrade time, so the service appends
`&model=...` to the session URL at connect time and strips the model
from the session configuration it sends afterwards (the bound session
refuses an update naming one). The session offers no server-side turn
detection yet, so the service requires the pipeline's local VAD
(e.g. Silero), which drives the audio-buffer commits.

Final transcripts are commit-driven: the server finalizes a turn only
when the client commits the buffer, so finals arrive at utterance
boundaries — each local-VAD stop, and input end — rather than
continuously, and interim text between boundaries is not durable. The
service holds audio back until the session is configured (appending
before the session update would lock the session out of
transcription), so an utterance that starts immediately after the
pipeline starts still produces its final. A final committed at input
end races the connection teardown and may not be observed without an
error, so a pipeline that must observe every final should end input
on a VAD-stop boundary.

```python
from urun_pipecat import UrunSTTService

stt = UrunSTTService()  # uses URUN_API_KEY from the environment
```

Maintained by [uRun](https://urun.sh). See the
[uRun docs](https://docs.urun.sh) for the inference API reference.

## Installation

```bash
pip install urun-pipecat
```

or with [uv](https://docs.astral.sh/uv/):

```bash
uv add urun-pipecat
```

## Usage

```python
from urun_pipecat import UrunLLMService

llm = UrunLLMService()  # uses URUN_API_KEY from the environment
```

or explicitly:

```python
llm = UrunLLMService(
    api_key="urun_sk_...",
    settings=UrunLLMService.Settings(
        model="qwen3.8-27b",  # any id from GET /v1/models
        system_instruction="You are a helpful voice assistant.",
    ),
)
```

Use it anywhere a Pipecat LLM service fits, e.g. in a `Pipeline`:

```python
pipeline = Pipeline(
    [
        transport.input(),
        stt,
        user_aggregator,
        llm,  # <- UrunLLMService
        tts,
        transport.output(),
        assistant_aggregator,
    ]
)
```

See the examples shipped inside the package for complete, runnable voice
pipelines:

- [`urun_pipecat/examples/foundational.py`](src/urun_pipecat/examples/foundational.py)
  — a Daily room voice pipeline with a live microphone and speaker.
- [`urun_pipecat/examples/recorded.py`](src/urun_pipecat/examples/recorded.py)
  — the same pipeline over a recording: the input WAV is spoken into the
  pipeline at real time and the bot's reply is written back as a WAV, no
  microphone or room needed.

## Environment variables

| Variable | Required | Description |
| --- | --- | --- |
| `URUN_API_KEY` | yes (unless `api_key` is passed) | A uRun organization API key. |
| `URUN_BASE_URL` | no | Base URL of the chat and speech lanes, overriding the hosted default. |
| `URUN_STT_BASE_URL` | no | WebSocket base URL of the realtime transcription lane, overriding the hosted default. |
| `URUN_MODEL` | no | Chat model id; any id from `GET /v1/models`. |
| `URUN_TTS_MODEL` | no | Speech model id. |
| `URUN_STT_MODEL` | no | Transcription model id. |
| `DAILY_ROOM_URL` | for the foundational example | Daily room URL for the voice pipeline. |
| `DAILY_TOKEN` | no | Daily meeting token for the foundational example. |

## Running the examples

Both examples build the same voice pipeline: Silero VAD and the three uRun
services — the LLM (`UrunLLMService`), streaming STT (`UrunSTTService`
over uRun's realtime transcription session, `nemotron-3.5-asr:fp16`; the
pipeline's local VAD drives the commits), and TTS (`UrunTTSService`:
`qwen3-tts-customvoice:bf16`, voice "Ryan", 24 kHz).

```bash
pip install "urun-pipecat[example]"
export URUN_API_KEY="urun_sk_..."

# A live room conversation (needs a Daily room):
export DAILY_ROOM_URL="https://your-domain.daily.co/?room=..."
python -m urun_pipecat.examples.foundational

# Or a recorded one (no room, no microphone): speak a WAV into the
# pipeline and get the bot's reply back as a WAV. The input must be mono
# 16-bit 24 kHz PCM — convert with `ffmpeg -i input.wav -ar 24000 -ac 1
# -c:a pcm_s16le input-24k.wav`.
python -m urun_pipecat.examples.recorded input-24k.wav
```

## Models

uRun has no default model: `GET /v1/models` with your API key is the
authoritative list. The service's default model constant is a convenience
only; pass your own via `settings=UrunLLMService.Settings(model=...)`. See
the [uRun inference API docs](https://docs.urun.sh) for the request/response
contract, including how reasoning streams on `reasoning_content`.

## Version compatibility

Tested with [pipecat-ai](https://pypi.org/project/pipecat-ai/) **1.11.0**
(the minimum) and **1.17.0** (current at the time of testing), via
`pipecat-ai[openai]`; the example also needs the `daily` and `silero`
extras. The dependency is pinned `>=1.11.0,<2.0`.

The test suite runs offline, against local fakes of uRun's lanes, and is
run against both versions:

```bash
python -m venv .venv-min
.venv-min/bin/pip install "pipecat-ai[openai]==1.11.0" -e ".[dev,example]"
.venv-min/bin/python -m pytest tests -q

python -m venv .venv-current
.venv-current/bin/pip install "pipecat-ai[openai]==1.17.0" -e ".[dev,example]"
.venv-current/bin/python -m pytest tests -q
```

## License

BSD-2-Clause. See [LICENSE](LICENSE).

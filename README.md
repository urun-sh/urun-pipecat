# urun-pipecat

`UrunRealtimeVoiceService` puts [uRun](https://urun.sh)'s `voice-agent` session in a [Pipecat](https://pipecat.ai) pipeline: one WebSocket takes the user's speech and returns the agent's spoken reply, in place of separate STT, LLM and TTS services.

## Install

Python 3.11 or later:

```bash
pip install urun-pipecat
```

## API key

Create a key in the [uRun console](https://console.urun.sh/settings/api-keys) and export it:

```bash
export URUN_API_KEY="urun_sk_..."
```

The service reads `URUN_API_KEY` (or its `api_key` argument) and raises at construction when neither is set.

## Example

Put the service between your transport's input and output. The endpoint
detects turns itself, so the pipeline needs no VAD, STT or TTS:

```python
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.realtime.events import SessionProperties

from urun_pipecat import UrunRealtimeVoiceService


async def get_weather(params: FunctionCallParams, city: str):
    """Get the current weather for a city.

    Args:
        city: The city, e.g. "Paris".
    """
    await params.result_callback({"city": city, "weather": "sunny, 21 degrees"})


def build_pipeline(transport) -> Pipeline:
    voice = UrunRealtimeVoiceService(
        settings=UrunRealtimeVoiceService.Settings(
            system_instruction="You are a friendly voice assistant. Keep replies short.",
            session_properties=SessionProperties(tools=ToolsSchema(standard_tools=[get_weather])),
        ),
    )
    voice.register_direct_function(get_weather)
    user, assistant = LLMContextAggregatorPair(LLMContext())
    return Pipeline([transport.input(), user, voice, transport.output(), assistant])
```

`transport` is any Pipecat transport (Daily, SmallWebRTC, WebSocket, local
audio). The service sends the audio to the session at 24 kHz mono and
resamples it when the transport captures at another rate.

The instructions and tools in `Settings` are sent to the session; the endpoint
calls the tool, Pipecat runs `get_weather`, and the agent speaks the result.
Speaking over the agent stops its reply within about 0.2 s.

## Run the shipped example

The package ships a terminal demo: your microphone in, the agent's voice out
through your speakers, for 60 seconds. Wear headphones.

On Linux, the demo records and plays through the PipeWire command-line tools
(`pw-record`, `pw-play`, `pw-dump`). On Ubuntu or Debian:

```bash
sudo apt install pipewire-bin
```

On macOS and Windows, `pip install urun-pipecat` already installed the audio
backend.

```bash
python -m urun_pipecat.examples.mic --check-mic   # two-second capture check; no API key needed
python -m urun_pipecat.examples.mic               # a 60-second voice session
```

Speak when the status line shows `●  Listening…`. Your words appear as a grey
line; the agent's reply appears as text while it plays.

## Take a restaurant order

With the same microphone setup and `URUN_API_KEY`, put on headphones and run:

```bash
python -m urun_pipecat.examples.restaurant
```

The restaurant demo runs for up to three minutes and accepts the same microphone
options as `mic`. Speak first. Wait for each reply before making the next change:

1. “Sam here. For pickup at 7:30 PM, two veggie burgers, one large fries and two lemonades.”
2. “Swap one burger for a chicken sandwich. No onions on the veggie burger.”
3. “Make that one lemonade and move pickup to 8 PM. Read back my order.”

The menu is $8 per veggie burger, $10 per chicken sandwich, $4 per large fries
and $3 per lemonade. The totals are **$26, $28 and $25**, with no tax or fees.
`update_cart` sets quantities and calculates the total in Python. `get_cart`
reads the current order. Listen for missed changes and repeat them if needed.
Each session starts empty. This demo sends audio to uRun but never submits an
order or collects payment. Press Ctrl+C to exit.

## Limits

- Only the `voice-agent` model is available: one endpoint does turn
  detection, speech recognition, the reply and the voice. You can't pick
  separate speech-to-text, LLM or text-to-speech models.
- Tools set in `Settings(session_properties=...)` are sent when the session
  starts, so they're available from the first turn. Tools set on the
  `LLMContext` are also sent — in the session update that follows the first
  context frame — and they replace the tools set in `Settings` rather than
  adding to them. Pass a tool in `Settings` when it must be callable at any
  time, including the first turn.
- The endpoint ends the user's turn after 500 ms of silence.
- When the user cuts a reply short, its transcript still holds the whole
  reply the model wrote, including the words that were never played.
- A new session can wait for capacity before it starts. While it waits, the
  server sends only `session.queued` events. With four sessions opened at
  once, the third waited 3 s and the fourth 14 s.

## Compatibility and license

- Python 3.11, 3.12 and 3.13.
- `pipecat-ai[openai]>=1.11,<2`. CI tests the oldest supported version,
  1.11.0, and the newest release the range resolves to.

BSD 2-Clause; see [LICENSE](https://github.com/urun-sh/urun-pipecat/blob/main/LICENSE).
Changes are listed in
[CHANGELOG.md](https://github.com/urun-sh/urun-pipecat/blob/main/CHANGELOG.md);
to report a vulnerability, see
[SECURITY.md](https://github.com/urun-sh/urun-pipecat/blob/main/SECURITY.md).

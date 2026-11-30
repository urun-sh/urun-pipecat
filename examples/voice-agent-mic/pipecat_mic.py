"""Talk to uRun's combined voice-agent endpoint through a Pipecat pipeline.

The pipeline is the idiomatic Pipecat shape — mic capture, the
``UrunRealtimeVoiceService`` speech-to-speech session, speaker playback —
so the library owns the realtime session: the dial, the continuous audio
including silence, the server's turn detection, and the teardown. The
application code never opens a WebSocket.

The one session also transcribes the user's speech: the service's session
properties configure input transcription (``session.audio.input.transcription``),
and the parent emits the transcript upstream as ``InterimTranscriptionFrame``
deltas and a ``TranscriptionFrame`` final — the user captions. No second
inference session, no second connection: the voice-only ``--no-captions``
run simply omits the transcription config from the session update.

With captions on, the run also opts into the endpoint's replaceable
speech-in-progress hypothesis (``--no-preview`` declines): while the user
speaks, the interim caption shows the whole current hypothesis, each
revision replacing the last, and the completed transcript still commits
the turn as before. The preview is display-only — it never enters the
conversation.

While the session runs, one status line carries its state and the
conversation renders beneath it as captions — see ``terminal_ui`` and the
example's README. Piped output gets plain, once-per-state lines instead.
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
    from .terminal_ui import VoiceTerminal
else:
    # Run as a plain script from the example directory: the script's own
    # directory supplies the sibling module.
    from microphone import SAMPLE_RATE, MicrophoneError, MicStream, select_microphone
    from terminal_ui import VoiceTerminal
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    LLMFullResponseEndFrame,
    StartFrame,
    TranscriptionFrame,
    TTSTextFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.openai.realtime.events import (
    AudioConfiguration,
    AudioInput,
    InputAudioTranscription,
    SessionProperties,
)
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

from urun_pipecat import (
    URUN_REALTIME_URL,
    TranscriptPreviewResult,
    UrunRealtimeVoiceService,
)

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


class TerminalFeedback(BaseObserver):
    """Feeds the terminal UI from the pipeline's frames, without injecting
    a processor: capture reaching the session, the first non-silent mic
    signal, the reply's playout start and end (the output transport's own
    speaking events), the agent's transcript pieces and their completion,
    the user's captions from the voice session's own input transcription,
    and every error frame. A session that sits quiet after its start is
    then diagnosable at a glance — capture but no signal means the source
    is silent; signal but no reply means the endpoint heard nothing it
    answered.

    Speaking and its end come from the output transport's
    ``BotStartedSpeakingFrame`` / ``BotStoppedSpeakingFrame``, not from
    ``TTSAudioRawFrame`` / ``TTSStoppedFrame``: audio frames mark what the
    service has *generated* — ``TTSStoppedFrame`` arrives while chunks are
    still queued for playback — while the bot frames bracket what the
    speaker actually *plays*, so the status returns to listening only when
    the reply has audibly finished. Both frames travel the pipeline twice
    (a downstream twin from the transport and an upstream twin); only the
    first twin seen is handled — the observer dedupes by frame and sibling
    id, which also covers pipecat versions that deliver every push of a
    frame to the observer.

    The transcript's commit is separate from the playback: it finalizes on
    ``LLMFullResponseEndFrame`` — the response's text is complete there —
    whenever that comes relative to the playout's end, and the playout's
    end commits as a fallback (accumulated text, else "audio only") if the
    transcript never finalized. Only ``TTSTextFrame`` carries the agent's
    transcript here: the parent pushes an ``LLMTextFrame`` alongside every
    transcript text frame, and consuming both would double every caption.
    """

    def __init__(self, terminal: VoiceTerminal):
        super().__init__(observe_every_push=False)
        self._terminal = terminal
        self._mic_streaming = False
        self._mic_signal = False
        # The user's caption, from the voice session's own input
        # transcription. The endpoint's interim deltas are fragments of the
        # turn's text, so they accumulate into the running partial the UI
        # replaces in place; the completed transcript is the turn's whole
        # text and commits once. ``_user_partial_item`` is the conversation
        # item the partial belongs to, so a new item's first delta drops the
        # previous turn's unfinalized text instead of folding it in;
        # ``_user_final_item`` is the item whose final already committed, so
        # a repeated final — and deltas straggling past it — cannot commit
        # or un-commit the turn twice.
        self._user_partial = ""
        self._user_partial_item = None
        self._user_final_item = None
        # Whether the endpoint's replaceable hypothesis is driving the
        # interim caption for the current turn. A preview revision REPLACES
        # the partial wholesale (it is the whole hypothesis so far, not a
        # fragment), and while it drives, the committed interim deltas —
        # fragments of already-stable text — are ignored: the hypothesis
        # shows everything they would add. The completed transcript ends
        # the preview's turn and commits as before, preview or not.
        self._preview_active = False
        # Frame ids already acted on. The worker honors
        # ``observe_every_push=False`` only from newer pipecats; older ones
        # deliver every push of a frame — each hop of its journey — so the
        # observer dedupes by id itself. A frame's downstream/upstream twins
        # share ``broadcast_sibling_id``, so a speaking bracket counts once
        # whichever twin is seen first. Bounded sessions keep this small.
        self._handled: set[str] = set()

    def _first_seen(self, frame: Frame) -> bool:
        ids = {frame.id}
        sibling = getattr(frame, "broadcast_sibling_id", None)
        if sibling:
            ids.add(sibling)
        if ids & self._handled:
            return False
        self._handled |= ids
        return True

    async def on_push_frame(self, data: FramePushed):
        frame = data.frame
        if (
            isinstance(frame, InputAudioRawFrame)
            and data.direction == FrameDirection.DOWNSTREAM
        ):
            if not self._mic_streaming:
                self._mic_streaming = True
                self._terminal.on_mic_streaming()
            if not self._mic_signal:
                pcm = memoryview(frame.audio).cast("h")
                if max(map(abs, pcm), default=0) >= MIC_SIGNAL_PEAK:
                    self._mic_signal = True
                    self._terminal.on_mic_signal()
        elif isinstance(frame, BotStartedSpeakingFrame):
            if self._first_seen(frame):
                self._terminal.on_agent_reply()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            if self._first_seen(frame):
                self._terminal.on_agent_playout_ended()
        elif isinstance(frame, TTSTextFrame):
            if self._first_seen(frame):
                self._terminal.on_agent_text(frame.text)
        elif isinstance(frame, LLMFullResponseEndFrame):
            if self._first_seen(frame):
                self._terminal.on_agent_transcript_final()
        elif isinstance(frame, InterimTranscriptionFrame):
            if self._first_seen(frame):
                self._on_user_partial(frame)
        elif isinstance(frame, TranscriptionFrame):
            if self._first_seen(frame):
                self._on_user_final(frame)
        elif isinstance(frame, ErrorFrame):
            self._terminal.error(frame.error)

    def _on_user_partial(self, frame: InterimTranscriptionFrame):
        """One interim delta of the user's turn: extend the running partial.

        A preview revision (``result`` is a ``TranscriptPreviewResult``) is
        not a fragment: it is the endpoint's whole hypothesis for the
        utterance so far, so it REPLACES the running partial — and once it
        drives, the plain interim deltas are ignored, because the
        hypothesis already shows the text they commit. A preview for the
        item whose final already committed is a straggler from a closed
        turn and is dropped.

        Plain deltas are fragments, so they accumulate into the turn's
        running text and the UI replaces its interim line in place. A delta
        for a different conversation item starts a new turn: whatever the
        last one left unfinalized is stale and is dropped rather than folded
        into the new text. A delta for the item whose final already
        committed is a straggler from a closed turn and is dropped too.
        """
        if isinstance(frame.result, TranscriptPreviewResult):
            if frame.result.item_id is not None and frame.result.item_id == self._user_final_item:
                return
            self._preview_active = True
            self._user_partial = frame.text
            self._user_partial_item = frame.result.item_id
            if self._user_partial.strip():
                self._terminal.on_user_caption(self._user_partial, False)
            return
        if self._preview_active:
            return
        item = getattr(frame.result, "item_id", None)
        if item is not None and item != self._user_partial_item:
            self._user_partial = ""
            self._user_partial_item = item
        if item is not None and item == self._user_final_item:
            return
        self._user_partial += frame.text
        if self._user_partial.strip():
            self._terminal.on_user_caption(self._user_partial, False)

    def _on_user_final(self, frame: TranscriptionFrame):
        """The user's completed transcript: commit it, once per item.

        The final carries the turn's whole text, so it replaces any running
        partial — preview-driven or accumulated — rather than extending it,
        and it ends the preview's turn: the next utterance's hypothesis
        starts from a clean line. A final whose item already committed is
        the endpoint's repeat, not a new turn, and is dropped — a committed
        turn never commits twice.
        """
        item = getattr(frame.result, "item_id", None)
        if item is not None and item == self._user_final_item:
            return
        self._user_final_item = item
        self._user_partial = ""
        self._user_partial_item = None
        self._preview_active = False
        self._terminal.on_user_caption(frame.text, True)


def _voice_settings(user_captions: bool):
    """The voice session's settings: input transcription when captions are on.

    Transcription rides the parent's session properties — the
    ``session.audio.input.transcription`` object the OpenAI Realtime API
    (and uRun's realtime proxy) defines — so the one voice session also
    transcribes the user's speech, and the parent emits the transcript
    upstream as ``InterimTranscriptionFrame`` deltas and a
    ``TranscriptionFrame`` final. The config is the model-free empty object:
    the endpoint transcribes with the model the session is bound to, and it
    rejects an update that names another one — Pipecat's default field value
    is OpenAI's ``gpt-realtime-whisper``, so it is left unset. ``None`` sends
    no transcription config, so the session transcribes nothing: that is
    ``--no-captions``.
    """
    if not user_captions:
        return None
    # ``model_construct`` skips Pipecat's ``model`` default: the field is a
    # plain string, so ``None`` cannot pass validation anywhere, but the
    # settings' ``exclude_none`` dump is what turns it into the empty
    # ``session.audio.input.transcription = {}`` the endpoint accepts.
    transcription = InputAudioTranscription.model_construct(model=None)
    return UrunRealtimeVoiceService.Settings(
        session_properties=SessionProperties(
            audio=AudioConfiguration(input=AudioInput(transcription=transcription))
        )
    )


def build_pipeline(
    mic: MicStream,
    speaker: FrameProcessor,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    user_captions: bool = True,
    user_previews: bool = True,
    on_session_event=None,
) -> Pipeline:
    """The voice-agent pipeline: mic capture, the service, speaker playback.

    ``api_key`` and ``base_url`` default to the uRun key environment and the
    hosted voice-agent endpoint; the overrides exist so tests can target a
    local fake of the endpoint. ``user_captions`` turns the session's own
    input transcription on (the default) or off — the ``--no-captions``
    voice-only baseline sends no transcription config and gets no user
    captions; ``user_previews`` opts the session into the endpoint's
    replaceable speech-in-progress hypothesis (the default, captions
    only — the preview rides the transcript lane); ``on_session_event``
    receives the voice session's queued/ready/failed status.
    """
    transport = MicSpeakerTransport(mic, speaker)
    service = UrunRealtimeVoiceService(
        model="voice-agent",
        api_key=api_key,
        base_url=base_url or URUN_REALTIME_URL,
        session_events=on_session_event,
        settings=_voice_settings(user_captions),
        transcript_preview=user_captions and user_previews,
    )
    return Pipeline([transport.input(), service, transport.output()])


async def run_session(
    mic: MicStream,
    speaker: FrameProcessor,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    terminal: VoiceTerminal | None = None,
    user_captions: bool = True,
    user_previews: bool = True,
    session_seconds: float = SESSION_SECONDS,
):
    """Run one bounded session over the built pipeline until it ends.

    The same wiring ``main()`` uses, parameterized so tests can drive the
    real transport, the real service, and the bounded end with a synthetic
    mic, a local endpoint, and an in-memory speaker. ``terminal`` receives
    the session's states and captions (one is created for stdout when not
    given); ``user_captions`` turns the session's input transcription on or
    off; ``user_previews`` opts in or out of the replaceable hypothesis.
    """
    if terminal is None:
        terminal = VoiceTerminal()
    worker = PipelineWorker(
        build_pipeline(
            mic,
            speaker,
            api_key=api_key,
            base_url=base_url,
            user_captions=user_captions,
            user_previews=user_previews,
            on_session_event=terminal.on_session_event,
        ),
        params=PipelineParams(
            audio_in_sample_rate=SAMPLE_RATE, audio_out_sample_rate=SAMPLE_RATE
        ),
    )
    worker.add_observer(TerminalFeedback(terminal))
    runner = WorkerRunner()
    await runner.add_workers(worker)

    ended: list[str] = []

    async def end_session():
        await asyncio.sleep(session_seconds)
        reason = f"{session_seconds:g}s limit reached, ending"
        ended.append(reason)
        terminal.on_session_ended(reason)
        await worker.queue_frame(EndFrame())

    bounded = asyncio.create_task(end_session())
    try:
        await runner.run()
    finally:
        bounded.cancel()
        if not ended:
            # A capture failure or dropped session can end the pipeline
            # before the timer: close the status out rather than leave it
            # live.
            terminal.on_session_ended("ended")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", help="Skip picker with a PipeWire node name or portable device")
    parser.add_argument("--check-mic", action="store_true", help="Test capture without inference")
    parser.add_argument(
        "--no-captions",
        action="store_true",
        help="Voice only: no input transcription on the session (latency baseline)",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help=(
            "Captions from the completed transcripts alone: decline the endpoint's"
            " replaceable speech-in-progress hypothesis (implied by --no-captions)"
        ),
    )
    parser.add_argument(
        "--debug", action="store_true", help="Show Pipecat and session logs (quiet by default)"
    )
    args = parser.parse_args()
    if not args.debug:
        # Quiet by default: the terminal carries the session's state, and
        # Pipecat's per-frame logging would garble the live status line.
        # --debug restores the full log stream.
        from loguru import logger

        logger.remove()
        logger.add(sys.stderr, level="WARNING")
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
            terminal = VoiceTerminal()
            # Captions are the voice session's own input transcription;
            # --no-captions runs the session without the transcription
            # config — no second session to construct or dial. The preview
            # opt-in rides the transcript lane, so --no-captions implies it.
            await run_session(
                mic,
                speaker.output(),
                terminal=terminal,
                user_captions=not args.no_captions,
                user_previews=not args.no_preview,
            )
        finally:
            await mic.stop()

    asyncio.run(main_async())


if __name__ == "__main__":
    main()

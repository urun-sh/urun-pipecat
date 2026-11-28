"""The voice-agent example's terminal UI: one status line, live captions.

The conversation renders as a scrolling transcript under one status line.
On a terminal the status line and the caption being written are redrawn in
place — an interim user caption replaces itself until the final text lands
— and committed turns scroll up above them. Piped output gets the same
words with no escape sequences: state changes, final captions, and errors
print as plain lines, so scripts and logs stay readable.

Nothing here opens audio or a network connection: the module renders state
that the pipeline wiring feeds it.
"""

import re
import shutil
import sys
import unicodedata

# Status text per state, in the mockup's voice. The status line is the
# session's single source of truth on a terminal: one line, replaced in
# place, so a quiet minute is diagnosable at a glance.
STATUS = {
    "connecting": "◌  Connecting…",
    "queued": "◌  Waiting for voice capacity…",
    "ready": "●  Ready — speak now",
    "listening": "●  Listening…",
    "replying": "◖  Agent replying",
    "ended": "○  Session ended",
}

# The piped rendering of each state: the example's concise milestone lines,
# so scripts and logs keep the wording they know. A state prints once; the
# mic's signal line is printed by the signal itself (a real one), not by
# the post-reply resting state that also shows as listening.
STATUS_PLAIN = {
    "connecting": "session: connecting",
    "queued": "session: queued",
    "ready": "session: ready",
    "listening": None,
    "replying": "agent: reply",
    "ended": "session: ended",
}

GREEN = "\x1b[38;2;139;226;186m"
GREY = "\x1b[90m"
BOLD = "\x1b[1m"
RESET = "\x1b[0m"


class VoiceTerminal:
    """Renders the voice session: status line, captions, session notes.

    The pipeline wiring calls the ``on_*`` methods as frames and session
    events arrive; the terminal keeps the status line current and renders
    captions as they commit. Interim user captions replace themselves in
    place on a terminal and are skipped when piped; final captions, agent
    turns, and state changes always render.

    ``is_tty`` decides styling and in-place updates. Pass ``stream`` to
    render somewhere other than stdout (tests render into a buffer).
    """

    def __init__(
        self,
        *,
        stream=None,
        is_tty: bool | None = None,
        session_seconds: int = 60,
    ):
        self._stream = stream if stream is not None else sys.stdout
        if is_tty is None:
            is_tty = bool(getattr(self._stream, "isatty", lambda: False)())
        self._tty = is_tty
        self._session_seconds = session_seconds
        # Session facts the status line combines: the backend half arrives
        # as a session event, the mic half as capture milestones.
        self._backend_ready = False
        self._mic_streaming = False
        self._status_key = "connecting"
        self._status_detail: str | None = None
        # The caption being written, live: ("user" | "agent", text, grey?).
        # A user interim replaces itself; agent text accumulates chunk by
        # chunk until the reply's audio ends.
        self._live_caption: tuple[str, str, bool] | None = None
        # Text gathered for the agent's current reply; a reply that ends
        # with none renders as audio-only rather than a fabricated
        # transcript.
        self._agent_spoke = False
        self._agent_text: list[str] = []
        # A finished text-bearing turn's straggler: transcript deltas that
        # streamed in after its transcript committed, collected here so
        # the next boundary commits them on their own line instead of
        # folding them into the next reply's transcript. Only a turn that
        # had a transcript collects one (`_collect_straggler`): after a
        # text-less turn, gap text is the next reply's head.
        self._straggler: list[str] = []
        self._collect_straggler = False
        # Whether this turn's transcript endpoint has answered with text.
        # Past that point the reply's text stream is complete, so once
        # its playout drains too, further text is the next reply's.
        self._transcript_final_seen = False
        # Per-turn: whether this turn's transcript has been committed
        # already and whether its audio has finished playing — the two
        # completions are independent and can land in either order.
        self._transcript_committed = False
        self._playout_ended = False
        # Lines committed above the live region since the last draw (the
        # queue both renderings drain), the TTY history they accumulate
        # into, and the TTY region's shape: the rows the last refresh
        # drew and the screen row its first drawn line sits on (None
        # until the first draw anchors the region to the screen bottom).
        self._pending_committed: list[str] = []
        self._history: list[str] = []
        self._region_rows = 0
        self._region_top: int | None = None
        self._footer_shown = False
        self._mic_note_printed = False
        self._signal_note_printed = False
        self._printed_states: set[str] = set()

    # -- wiring entry points -------------------------------------------------

    def on_session_event(self, event: str, detail: str | None = None):
        """Backend status from the voice service: queued / ready / failed."""
        if event == "queued":
            self._status_key = "queued"
            self._status_detail = None if detail is None else _sanitize(detail)
        elif event == "ready":
            self._backend_ready = True
            if self._status_key == "queued":
                # Out of the queue: the both-sides gate decides what the
                # status shows from here.
                self._status_key = "connecting"
        elif event == "failed":
            self.error(f"session admission failed{f': {detail}' if detail else ''}")
        self.refresh()

    def on_mic_streaming(self):
        """Capture is reaching the session (silence included)."""
        self._mic_streaming = True
        if not self._tty and not self._mic_note_printed:
            self._mic_note_printed = True
            self.note("mic: streaming")
        self.refresh()

    def on_mic_signal(self):
        """The first non-silent mic audio: the user is speaking."""
        if self._status_key not in ("replying", "ended"):
            self._status_key = "listening"
        if not self._tty and not self._signal_note_printed:
            # The piped milestone means exactly this: a real mic signal.
            # The post-reply resting state re-enters "listening" without
            # one, so it prints nothing there.
            self._signal_note_printed = True
            self.note("mic: signal")
        self.refresh()

    def on_agent_reply(self):
        """The transport's playout of the reply started: a new turn.

        Text may legitimately arrive before the playout does, so whatever
        the buffer already holds belongs to this reply. The one exception
        is a finished text-bearing turn's straggler — text that streamed
        in after that turn's transcript committed — which commits here as
        its own line rather than joining this reply's transcript.
        """
        if self._straggler:
            text = "".join(self._straggler).strip()
            if text:
                self._commit("agent", text)
            self._straggler.clear()
        self._collect_straggler = False
        self._transcript_final_seen = False
        self._agent_spoke = True
        self._transcript_committed = False
        self._playout_ended = False
        self._status_key = "replying"
        self.refresh()

    def on_agent_text(self, text: str):
        """A piece of the agent's transcript, streamed or done-derived.

        Text alone does not move the status line: the reply status is
        playout's to declare, and transcript deltas can arrive before any
        audio does. Text that arrives mid-turn but after this turn's
        transcript committed is that turn's straggler; once the turn is
        over — its endpoint answered and its playout drained — new text
        is the next reply's own head, buffering for the turn it belongs
        to.
        """
        turn_over = self._transcript_final_seen and self._playout_ended
        text = _sanitize(text)
        if self._transcript_committed and self._collect_straggler and not turn_over:
            self._straggler.append(text)
            self._live_caption = ("agent", "".join(self._straggler), False)
        else:
            self._agent_text.append(text)
            self._live_caption = ("agent", "".join(self._agent_text), False)
        self.refresh()

    def on_agent_transcript_final(self):
        """The turn's transcript is complete: commit it now, independently
        of when the reply's audio finishes playing."""
        text = "".join(self._agent_text).strip()
        straggler = "".join(self._straggler).strip()
        if self._transcript_committed:
            # A final that lands after this turn already committed: the
            # playout-end fallback beat the transcript endpoint to it, and
            # text kept streaming in afterwards. The reply played audio,
            # so the late text is its transcript — committed once, as its
            # own line, and the buffer clears with it.
            self._transcript_final_seen = True
            late = straggler or text
            if late:
                self._commit("agent", late)
                self._straggler.clear()
                self._agent_text.clear()
                self._live_caption = None
                self.refresh()
            return
        if not self._agent_spoke:
            return
        self._transcript_committed = True
        if text:
            self._commit("agent", text)
            # The turn had a transcript: any text still in flight after
            # this is its straggler, collected separately — until the
            # turn closes (endpoint answered and playout drained), after
            # which new text is the next reply's own.
            self._collect_straggler = True
            self._transcript_final_seen = True
        elif self._playout_pending():
            # Audio played (or is still playing) with no transcript: say
            # so rather than invent one.
            self._commit("agent", "audio only", grey=True)
        self._agent_text.clear()
        self._live_caption = None
        self.refresh()

    def _playout_pending(self) -> bool:
        """Whether reply audio has been seen but not yet fully played."""
        return self._agent_spoke and not self._playout_ended

    def on_agent_playout_ended(self):
        """The reply's audio finished playing through the output transport."""
        self._playout_ended = True
        if self._agent_spoke and not self._transcript_committed:
            # The transcript never finalized (or arrives later): commit
            # what accumulated, or the audio-only fallback.
            self._transcript_committed = True
            text = "".join(self._agent_text).strip()
            if text:
                self._commit("agent", text)
                # The turn had a transcript: any text still in flight
                # after this is its straggler, collected separately. The
                # transcript endpoint has not answered yet, so
                # `_transcript_final_seen` stays False and the gap text
                # stays this turn's until its final lands.
                self._collect_straggler = True
            else:
                self._commit("agent", "audio only", grey=True)
            self._agent_text.clear()
            self._live_caption = None
        # The mic is still open; the next turn is the user's again.
        self._agent_spoke = False
        if self._status_key != "ended":
            # The session's end is terminal: playout that drains after the
            # session timer does not bring the status line back to life.
            self._status_key = "listening" if self._mic_streaming else "ready"
        self.refresh()

    def on_agent_turn_ended(self):
        """Compatibility wrapper: transcript final and playback end in one."""
        self.on_agent_transcript_final()
        self.on_agent_playout_ended()

    def on_user_caption(self, text: str, final: bool):
        """The transcription session's interim or final user caption."""
        text = _sanitize(text)
        if final:
            stripped = text.strip()
            if stripped:
                self._commit("user", stripped)
            self._live_caption = None
        elif text.strip():
            self._live_caption = ("user", text, True)
        self.refresh()

    def on_caption_error(self, message: str):
        """A caption-lane failure, isolated from the voice session.

        The caption lane reports its own failures pre-labeled
        ("captions: …"), so the note shows them verbatim.
        """
        self.note(_sanitize(message))
        self.refresh()

    def error(self, message: str):
        """Anything the pipeline reports, verbatim."""
        self.note(f"error: {_sanitize(message)}")
        self.refresh()

    def on_session_ended(self, reason: str):
        """The bounded session's end."""
        self._status_key = "ended"
        self._live_caption = None
        self.note(f"session: {_sanitize(reason)}")
        self.refresh()

    # -- rendering -----------------------------------------------------------

    def _status_key_now(self) -> str:
        if self._status_key == "ended":
            return "ended"
        if self._status_key == "queued":
            return "queued"
        if self._status_key in ("listening", "replying"):
            # Set only by real frames — a mic signal, a reply — so they
            # stand on their own.
            return self._status_key
        # "Ready" means both sides: the session configured and capture
        # streaming. Until then the status stays honest about which part
        # is still coming up.
        if not (self._backend_ready and self._mic_streaming):
            return "connecting"
        if self._status_key == "connecting":
            return "ready"
        return self._status_key

    def _status_line(self) -> str:
        key = self._status_key_now()
        text = STATUS[key]
        if key == "queued" and self._status_detail:
            text = f"{text} ({self._status_detail})"
        return f"{GREEN}{text}{RESET}" if self._tty else text

    def _commit(self, who: str, text: str, *, grey: bool = False):
        label = "You" if who == "user" else "Agent"
        if self._tty:
            body = f"{GREY}{text}{RESET}" if grey else text
            self._pending_committed.append(f"{BOLD}{label}{RESET}  {body}")
        else:
            prefix = "you" if who == "user" else "agent"
            self._pending_committed.append(f"{prefix}: {text}")

    def note(self, text: str):
        """A plain session note, committed above the live region."""
        self._pending_committed.append(f"{GREY}{text}{RESET}" if self._tty else text)

    def _caption_lines(self) -> list[str]:
        if not self._live_caption or not self._tty:
            # Piped output renders committed captions only: interim text
            # would spam a log with replaced-in-place fragments, and agent
            # chunks commit whole at the turn's end.
            return []
        who, text, grey = self._live_caption
        label = "You" if who == "user" else "Agent"
        style = GREY if grey else ""
        return [f"{BOLD}{label}{RESET}  {style}{text}{RESET}"]

    def _footer_line(self) -> str:
        footer = f"{self._session_seconds}s session limit  ·  Ctrl+C to exit"
        return f"{GREY}{footer}{RESET}" if self._tty else footer

    def _live_lines(self) -> list[str]:
        return [self._status_line(), *self._caption_lines(), self._footer_line()]

    def refresh(self):
        """Redraw: committed lines append above the live region.

        On a terminal the region is anchored to the screen's bottom row:
        the first refresh scrolls the cursor there, and every line the UI
        draws lands between that anchor and the bottom. The region never
        claims more rows than the terminal has — older history leaves the
        region (into the terminal's own scrollback, via the scrolls the
        newer lines force) instead of growing a rewind that can no longer
        reach its origin. Each refresh rewinds over exactly the rows the
        last one drew, erases them, and rewrites them in one write, so
        the row arithmetic holds whatever the live region's height does
        between refreshes. Piped output simply writes the committed lines
        and any state change; the footer prints once.
        """
        if self._tty:
            size = shutil.get_terminal_size()
            width, height = size.columns, max(size.lines, 1)
            self._history.extend(self._pending_committed)
            self._pending_committed.clear()
            # History beyond one screen can never be redrawn in place; the
            # scrolls of later refreshes carry it into real scrollback.
            if len(self._history) > height:
                del self._history[:-height]
            fresh = self._live_lines()
            drawn = [*self._history, *fresh]
            out = []
            top = self._region_top
            if top is None:
                # First draw: run the cursor down to the screen's bottom
                # row — a position every later refresh can rewind from
                # exactly — and draw upward from there. The newlines push
                # the shell's own screen into scrollback; nothing above
                # the anchor is erased.
                out.append("\n" * (height - 1))
                top = max(0, height - len(drawn))
                if len(drawn) > 1:
                    out.append(f"\r\x1b[{(height - 1) - top}A")
            elif self._region_rows > 1:
                # The cursor rests on the region's last drawn row; rewind
                # to the region's first row and start over.
                out.append(f"\r\x1b[{self._region_rows - 1}A")
            # Each drawn line is one physical row (see _fit): erased and
            # rewritten in place. A region that shrank — a taller terminal,
            # fewer live rows — erases the rows it no longer fills.
            stale = max(0, self._region_rows - len(drawn)) if top is not None else 0
            rows = [f"\x1b[2K{_fit(line, width)}\n" for line in drawn]
            rows.extend("\x1b[2K\n" for _ in range(stale))
            if rows:
                # The cursor rests on the last row the region drew: the
                # final newline would scroll the region's own top away.
                rows[-1] = rows[-1][:-1]
            out.extend(rows)
            self._stream.write("".join(out))
            # The writes may have scrolled the screen: everything above
            # the region's top leaves first, then the region's own oldest
            # rows — which are history lines, now in the terminal's
            # scrollback and never rewritten.
            written = len(drawn) + stale
            scrolled = max(0, top + written - height)
            lost = min(len(self._history), max(0, scrolled - top))
            if lost:
                del self._history[:lost]
            self._region_rows = written - max(0, scrolled - top)
            self._region_top = max(0, top - scrolled)
        else:
            fresh = self._live_lines()
            for line in self._pending_committed:
                self._stream.write(_plain(line) + "\n")
            self._pending_committed.clear()
            key = self._status_key_now()
            plain = STATUS_PLAIN.get(key)
            if key == "queued" and self._status_detail:
                plain = f"{plain} ({self._status_detail})"
            if plain and plain not in self._printed_states:
                self._printed_states.add(plain)
                self._stream.write(plain + "\n")
            if not self._footer_shown:
                self._stream.write(_plain(self._footer_line()) + "\n")
                self._footer_shown = True
        self._stream.flush()


_ESCAPE = re.compile(r"\x1b(?:\[[0-9:;<=>?]*[ -/]*[@-~]|[@-Z\\-_]|)")


def _sanitize(text: str) -> str:
    """Text from outside with terminal escapes removed, before the UI adds
    its own styling.

    Captions and error text come off the network, so an ESC in them must
    never reach the terminal: a styling sequence would be honored, a
    non-styling one (say ``ESC [ 2 J``) would clear the screen, and an
    unterminated ESC would swallow whatever follows it. The pattern covers
    CSI sequences, the two-byte ESC escapes, and a lone trailing ESC.
    """
    return _ESCAPE.sub("", text)


def _plain(text: str) -> str:
    """The same words without ANSI styling: escapes removed."""
    out = []
    i = 0
    while i < len(text):
        if text[i] == "\x1b":
            while i < len(text) and text[i] != "m":
                i += 1
            i += 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _fit(text: str, width: int) -> str:
    """One physical row, whatever the terminal's width.

    Every drawn line is truncated so the redraw's row arithmetic holds: a
    line the terminal would wrap occupies extra physical rows, and the
    next refresh's rewind would land short of the region and leave stale
    fragments behind. So the text is normalized first — row-breaking
    control characters become spaces, because a line break inside a drawn
    line is two rows no matter what the width says — and measured in
    terminal display cells, where wide characters (CJK, most emoji) take
    two columns and would wrap despite passing a character count. Escape
    sequences style without occupying columns; a truncated line ends with
    an ellipsis and a reset so nothing after the cut inherits whatever
    style the body had open.
    """
    text = "".join(
        " " if (ord(ch) < 32 or ch == "\x7f") and ch != "\x1b" else ch for ch in text
    )

    def cells(s: str) -> int:
        count, i = 0, 0
        while i < len(s):
            if s[i] == "\x1b":
                i = s.index("m", i) + 1
            else:
                count += 2 if unicodedata.east_asian_width(s[i]) in ("W", "F") else 1
                i += 1
        return count

    if cells(text) <= width:
        return text
    out = []
    visible = 0
    i = 0
    while i < len(text) and visible < width - 1:
        if text[i] == "\x1b":
            end = text.index("m", i) + 1
            out.append(text[i:end])
            i = end
        else:
            w = 2 if unicodedata.east_asian_width(text[i]) in ("W", "F") else 1
            if visible + w > width - 1:
                break
            out.append(text[i])
            visible += w
            i += 1
    out.append("…")
    out.append(RESET)
    return "".join(out)

"""The terminal UI in isolation: state line, captions, no fabricated text.

The UI is pure rendering: the wiring feeds it session events and frames,
and it renders in place on a terminal or as plain lines when piped. These
tests drive both renderings through the same sequences a session produces,
and the pipecat_mic fixture keeps the example modules importable the same
way test_mic_example.py does.
"""

import io
import re
import sys
import unicodedata
from pathlib import Path

import pytest

EXAMPLE_DIR = Path(__file__).resolve().parent.parent / "examples" / "voice-agent-mic"


@pytest.fixture
def terminal_ui():
    sys.path.insert(0, str(EXAMPLE_DIR))
    try:
        import terminal_ui

        yield terminal_ui
    finally:
        sys.path.remove(str(EXAMPLE_DIR))


def _feed_sequence(term):
    """The state sequence one ordinary turn produces."""
    term.on_session_event("ready")
    term.on_mic_streaming()
    term.on_mic_signal()
    term.on_user_caption("What's two plus", final=False)
    term.on_user_caption("What's two plus three?", final=True)
    term.on_agent_reply()
    term.on_agent_text("Five.")
    term.on_agent_turn_ended()


class TestPipedRendering:
    """Without a terminal: the same words, as readable lines."""

    def test_one_milestone_line_per_state(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=False)
        _feed_sequence(term)
        out = stream.getvalue()
        # Every state change is named, once, in session order; a state the
        # session re-enters (listening again after a reply) does not repeat.
        assert out.index("session: connecting") < out.index("session: ready")
        assert out.index("session: ready") < out.index("mic: signal")
        assert out.index("mic: signal") < out.index("agent: reply")
        assert out.count("mic: signal") == 1

    def test_final_captions_commit_and_interims_do_not_print(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=False)
        term.on_user_caption("Let me think", final=False)
        term.on_user_caption("What is two plus three?", final=True)
        out = stream.getvalue()
        assert "Let me think" not in out
        assert "you: What is two plus three?" in out

    def test_agent_text_commits_at_turn_end(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=False)
        term.on_agent_reply()
        term.on_agent_text("Five.")
        assert "Five." not in stream.getvalue()
        term.on_agent_turn_ended()
        assert "agent: Five." in stream.getvalue()

    def test_a_reply_without_text_shows_audio_only(self, terminal_ui):
        # No transcript arrived: the turn must not fabricate one.
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=False)
        term.on_agent_reply()
        term.on_agent_turn_ended()
        out = stream.getvalue()
        assert "agent: reply" in out
        assert "audio only" in out
        assert "agent: Five" not in out

    def test_no_ansi_escapes_reach_a_pipe(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=False)
        _feed_sequence(term)
        term.error("a note the network sent\x1b[2Jwith an escape in it")
        term.on_session_ended("60s limit reached, ending")
        out = stream.getvalue()
        assert "\x1b" not in out
        assert "error: a note the network sentwith an escape in it" in out
        assert "session: 60s limit reached, ending" in out

    def test_pipeline_errors_are_named(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=False)
        term.error("Error connecting to ws://fake")
        assert "error: Error connecting to ws://fake" in stream.getvalue()


class TestTerminalRendering:
    """On a terminal: styled lines, replaced in place."""

    def test_status_line_replaces_in_place(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True, session_seconds=60)
        term.on_session_event("ready")
        term.on_mic_streaming()
        first = stream.getvalue()
        # The live region is redrawn by rewinding over what was drawn —
        # a cursor-up escape — with the ready status.
        assert re.search(r"\x1b\[\d+A", first)
        assert "Listening…" in first
        before = len(first)
        term.on_mic_signal()
        second = stream.getvalue()[before:]
        assert "Listening…" in second
        # No committed lines yet: nothing new scrolled above the region.
        assert "you" not in second

    def test_interim_caption_is_grey_and_replaces_itself(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True)
        term.on_user_caption("What's two plu", final=False)
        grey_interim = "\x1b[90mWhat's two plu\x1b[0m" in stream.getvalue()
        assert grey_interim
        stream.seek(0)
        stream.truncate(0)
        term._pending_committed.clear()
        term.on_user_caption("What's two plus three?", final=True)
        out = stream.getvalue()
        # The final commits as a normal (unstyled-body) line above the
        # live region.
        assert "You" in out
        assert "What's two plus three?" in out

    def test_agent_text_streams_into_the_live_line(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True)
        term.on_agent_reply()
        term.on_agent_text("Fiv")
        assert "Fiv" in stream.getvalue()
        stream.seek(0)
        stream.truncate(0)
        term.on_agent_text("e.")
        assert "Five." in stream.getvalue()

    def test_agent_turn_commits_and_the_status_returns_to_listening(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True)
        term.on_session_event("ready")
        term.on_mic_streaming()
        term.on_mic_signal()
        term.on_agent_reply()
        term.on_agent_text("Five.")
        term.on_agent_turn_ended()
        out = stream.getvalue()
        # The turn's text is committed above the live region...
        assert "Agent" in out and "Five." in out
        # ...and the session is the user's again.
        assert "Listening…" in out

    def test_ended_state_shows_the_footer(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True, session_seconds=60)
        term.on_session_ended("60s limit reached, ending")
        out = stream.getvalue()
        assert "Session ended" in out
        assert "60s session limit" in out

    def test_queued_status_carries_the_reason(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True)
        term.on_session_event("queued", "queue-wait budget")
        assert "Waiting for voice capacity… (queue-wait budget)" in stream.getvalue()

    def test_admission_failure_is_reported(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=False)
        term.on_session_event("failed", "queue-wait budget expired")
        assert "session admission failed: queue-wait budget expired" in stream.getvalue()


class TestReadyRequiresBothSides:
    """'Ready' means the backend configured AND capture streaming."""

    def test_ready_waits_for_the_mic(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True)
        term.on_session_event("ready")
        assert "Connecting…" in stream.getvalue()
        stream.seek(0)
        stream.truncate(0)
        term._pending_committed.clear()
        term.on_mic_streaming()
        assert "Listening…" in stream.getvalue()

    def test_ready_waits_for_the_backend(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True)
        term.on_mic_streaming()
        term.on_mic_signal()
        assert "Listening…" not in stream.getvalue()
        assert "Connecting…" in stream.getvalue()


class _Screen:
    """A terminal grid, just enough for the UI's escapes: cursor-up,
    erase-line, and carriage return, with styling ignored.

    With a ``height``, the grid scrolls like a real terminal: a newline
    on the bottom row shifts every row up and pushes the topmost into
    scrollback, which is the behavior the redraw's row arithmetic has to
    survive.
    """

    def __init__(self, height: int | None = None):
        self.rows = [""]
        self.height = height

    def write(self, text: str):
        row, col = 0, 0
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == "\x1b":
                import re

                m = re.match(r"\x1b\[(\d+)A", text[i:])
                if m:
                    row = max(0, row - int(m.group(1)))
                    i += m.end()
                    continue
                m = re.match(r"\x1b\[2K", text[i:])
                if m:
                    self._set_row(row, "")
                    i += m.end()
                    continue
                m = re.match(r"\x1b\[[0-9;]*m", text[i:])
                if m:
                    i += m.end()
                    continue
                i += 1
                continue
            if ch == "\n":
                row += 1
                col = 0
                if self.height is not None and row >= self.height:
                    self.rows.pop(0)
                    row = self.height - 1
                self._ensure(row)
                i += 1
                continue
            if ch == "\r":
                col = 0
                i += 1
                continue
            self._ensure(row)
            line = self.rows[row]
            if col < len(line):
                line = line[:col] + ch + line[col + 1 :]
            else:
                line += ch
            self.rows[row] = line
            col += 1
            i += 1

    def _ensure(self, row: int):
        while len(self.rows) <= row:
            self.rows.append("")

    def _set_row(self, row: int, value: str):
        self._ensure(row)
        self.rows[row] = value

    def non_blank_rows(self) -> list[str]:
        return [row for row in self.rows if row.strip()]


class TestTerminalWidth:
    """Every drawn line is one physical row, and long lines cannot wrap
    the redraw's row arithmetic into stale fragments."""

    def test_long_lines_truncate_to_the_terminal_width(self, terminal_ui, monkeypatch):
        import os
        import shutil

        monkeypatch.setattr(
            shutil,
            "get_terminal_size",
            # Signature-compatible with the real function: pytest's
            # TerminalWriter calls it with fallback=(80, 24) when the
            # terminal width is resolved mid-run, and a zero-arg fake
            # would TypeError out of the whole session.
            lambda fallback=os.terminal_size((80, 24)): os.terminal_size((40, 24)),
        )
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True)
        term.on_mic_signal()
        term.on_user_caption("a" * 100, final=False)
        term.on_user_caption("b" * 100, final=True)
        term.on_agent_text("c" * 100)
        term.on_agent_turn_ended()
        screen = _Screen()
        screen.write(stream.getvalue())
        for row in screen.non_blank_rows():
            assert len(row) <= 40, row
        # The truncation is visible, not silent: the ellipsis marks the cut.
        assert "…" in stream.getvalue()

    def test_the_region_survives_a_long_turn(self, terminal_ui, monkeypatch):
        import os
        import shutil

        monkeypatch.setattr(
            shutil,
            "get_terminal_size",
            lambda fallback=os.terminal_size((80, 24)): os.terminal_size((40, 24)),
        )
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True)
        term.on_session_event("ready")
        term.on_mic_streaming()
        term.on_user_caption("word " * 40, final=False)
        term.on_user_caption("word " * 40, final=True)
        term.on_agent_reply()
        term.on_agent_text("reply " * 30)
        term.on_agent_turn_ended()
        term.on_session_ended("60s limit reached, ending")
        screen = _Screen()
        screen.write(stream.getvalue())
        rows = screen.non_blank_rows()
        joined = "\n".join(rows)
        # Each committed line appears exactly once, truncated to one
        # row, with no stale fragment rows from a drifted rewind.
        you = [row for row in rows if row.startswith("You  ")]
        agent = [row for row in rows if row.startswith("Agent  ")]
        assert len(you) == 1 and you[0].endswith("…"), rows
        assert len(agent) == 1 and agent[0].endswith("…"), rows
        assert "session: 60s limit reached, ending" in joined
        assert "Listening…" not in joined  # superseded long ago
        assert rows[-1] == "60s session limit  ·  Ctrl+C to exit"
        assert "○  Session ended" in rows[-2]


class TestReplyStatusIsPlayouts:
    """The reply status comes from the transport's playout, not text."""

    def test_text_before_playout_does_not_claim_replying(self, terminal_ui):
        # Transcript deltas can stream in before any audio does; the
        # status line stays the mic's until playout starts.
        tty = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=tty, is_tty=True)
        term.on_session_event("ready")
        term.on_mic_streaming()
        term.on_mic_signal()
        term.on_agent_text("Early text")
        assert "Listening…" in tty.getvalue()
        assert "Agent replying" not in tty.getvalue()

    def test_text_before_playout_prints_no_reply_milestone(self, terminal_ui):
        piped = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=piped, is_tty=False)
        term.on_agent_text("Early text")
        assert "agent: reply" not in piped.getvalue()


class TestLateTranscript:
    """Text and playout finish in either order; nothing bleeds between turns."""

    def test_a_final_after_the_audio_only_fallback_commits_its_text(self, terminal_ui):
        # Playout ended before the transcript endpoint answered: the turn
        # commits "audio only", and the late final still delivers the
        # reply's real text, once.
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=False)
        term.on_agent_reply()
        term.on_agent_playout_ended()
        term.on_agent_text("Hello")
        term.on_agent_transcript_final()
        out = stream.getvalue()
        assert out.count("audio only") == 1
        assert "agent: Hello" in out

    def test_late_text_commits_on_its_own_at_the_next_boundary(self, terminal_ui):
        # A text-bearing turn's transcript committed, and more of its text
        # streamed in afterwards: the next reply commits that straggler as
        # its own line and starts its transcript clean.
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=False)
        term.on_agent_reply()
        term.on_agent_text("Hello")
        term.on_agent_transcript_final()  # commits "Hello"
        term.on_agent_text(" there")  # streams in after the commit
        term.on_agent_reply()
        term.on_agent_text("Five.")
        term.on_agent_transcript_final()
        out = stream.getvalue()
        # The straggler commits as its own line at the boundary — split
        # from "Hello", but present and ordered before the new reply.
        assert "agent: there" in out
        assert "agent: Five." in out
        assert "thereFive" not in out  # never joined into one line
        assert out.index("agent: there") < out.index("agent: Five.")

    def test_early_text_of_the_next_reply_joins_its_own_transcript(self, terminal_ui):
        # A text-bearing turn is fully over — its transcript endpoint
        # answered and its playout drained: text arriving before the next
        # playout is that reply's own transcript, buffered for it. It must
        # not commit as a straggler line at the boundary, and the next
        # reply must not fall back to "audio only" when its transcript
        # already arrived.
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=False)
        term.on_agent_reply()
        term.on_agent_text("Hello")
        term.on_agent_transcript_final()  # commits "Hello"
        term.on_agent_playout_ended()  # the turn is over
        term.on_agent_text("Five.")  # the next reply, early
        term.on_agent_reply()
        term.on_agent_transcript_final()  # the next reply's transcript arrived
        out = stream.getvalue()
        assert out.count("audio only") == 0
        assert out.count("agent: Five.") == 1
        assert "agent: Hello" in out

    def test_text_after_a_textless_turn_belongs_to_the_next_reply(self, terminal_ui):
        # After a turn that committed "audio only", text arriving before
        # the next playout is that reply's own head, not a straggler.
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=False)
        term.on_agent_reply()
        term.on_agent_playout_ended()  # commits "audio only"
        term.on_agent_text("See you soon")  # the next reply, early
        term.on_agent_reply()
        term.on_agent_transcript_final()
        out = stream.getvalue()
        assert out.count("audio only") == 1
        assert "agent: See you soon" in out


class TestCaptionEscapes:
    """Caption and error text cannot carry terminal escapes to the screen."""

    def test_a_non_styling_escape_never_reaches_the_terminal(self, terminal_ui):
        # A clear-screen sequence inside a caption: stripped before the
        # UI adds its own styling, so it can neither clear the screen nor
        # make the renderer's escape arithmetic raise.
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True)
        term.on_user_caption("first\x1b[2Jsecond", final=True)
        screen = _Screen()
        screen.write(stream.getvalue())
        rows = screen.non_blank_rows()
        assert any("firstsecond" in row for row in rows), rows
        assert not any("\x1b[2J" in row for row in rows), rows

    def test_an_injected_style_cannot_restyle_the_line(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True)
        term.on_agent_reply()
        term.on_agent_text("\x1b[31mHello\x1b[0m there")
        term.on_agent_turn_ended()
        out = stream.getvalue()
        assert "Hello there" in out
        assert "\x1b[31m" not in out

    def test_an_unterminated_escape_cannot_swallow_text(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=False)
        term.on_user_caption("bad\x1b", final=True)
        term.error("boom\x1b[")
        out = stream.getvalue()
        assert "you: bad" in out
        assert "error: boom[" in out

    def test_gap_text_survives_even_an_out_of_order_boundary(self, terminal_ui):
        # The frame pipeline orders a turn's end before the next reply
        # starts, so this ordering cannot occur; but even if a turn's
        # boundary were lost, gap text commits exactly once rather than
        # vanishing between turns.
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=False)
        term.on_agent_reply()
        term.on_agent_playout_ended()  # commits "audio only"
        term.on_agent_text("Hello")  # the finished turn's late transcript
        term.on_agent_reply()  # the next reply, before the previous final
        term.on_agent_text("Five.")
        term.on_agent_transcript_final()
        out = stream.getvalue()
        assert out.count("Hello") == 1
        assert "audio only" in out
        assert "Five." in out


class TestSessionEndIsTerminal:
    """Once the session ends, drained playout cannot revive the status."""

    def test_playout_after_the_session_end_keeps_the_status_ended(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True)
        term.on_session_event("ready")
        term.on_mic_streaming()
        term.on_agent_reply()
        term.on_session_ended("60s limit reached, ending")
        before = len(stream.getvalue())
        term.on_agent_playout_ended()  # the pipeline drains after the timer
        tail = stream.getvalue()[before:]
        assert "Listening" not in tail and "Ready" not in tail
        assert "○  Session ended" in stream.getvalue()


def _cells(line: str) -> int:
    """Display cells a rendered row occupies, escapes excluded."""
    count, i = 0, 0
    while i < len(line):
        if line[i] == "\x1b":
            i = line.index("m", i) + 1
        else:
            count += 2 if unicodedata.east_asian_width(line[i]) in ("W", "F") else 1
            i += 1
    return count


class TestOnePhysicalRow:
    """A drawn line is one physical row, whatever arrives in the text."""

    def test_line_breaks_inside_a_caption_cannot_wrap(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True)
        term.on_user_caption("first\nsecond", final=True)
        screen = _Screen()
        screen.write(stream.getvalue())
        rows = screen.non_blank_rows()
        # The break became a space on one row; no fragment row exists.
        assert any("first second" in row for row in rows), rows
        assert not any(row.strip() in ("first", "second") for row in rows), rows

    def test_wide_characters_measure_as_two_cells(self, terminal_ui, monkeypatch):
        import os
        import shutil

        monkeypatch.setattr(
            shutil,
            "get_terminal_size",
            lambda fallback=os.terminal_size((80, 24)): os.terminal_size((40, 24)),
        )
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True)
        term.on_user_caption("字" * 60, final=True)
        screen = _Screen()
        screen.write(stream.getvalue())
        for row in screen.non_blank_rows():
            assert _cells(row) <= 40, row


class TestRegionFitsTheTerminal:
    """The redraw region never grows past the screen it lives on."""

    def test_a_long_session_stays_inside_the_screen(self, terminal_ui, monkeypatch):
        import os
        import shutil

        monkeypatch.setattr(
            shutil,
            "get_terminal_size",
            lambda fallback=os.terminal_size((40, 24)): os.terminal_size((40, 24)),
        )
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True)
        screen = _Screen(height=24)
        for turn in range(30):
            term.on_user_caption(f"q{turn}?", final=True)
            term.on_agent_reply()
            term.on_agent_text(f"a{turn}.")
            term.on_agent_turn_ended()
        screen.write(stream.getvalue())
        # The grid never grew past the screen: every rewind stayed within
        # reach, so no redraw scrolled the display out from under itself.
        assert len(screen.rows) <= 24, len(screen.rows)
        rows = screen.non_blank_rows()
        # Nothing is drawn twice, and the newest turn is whole on screen.
        assert len(rows) == len(set(rows)), rows
        joined = "\n".join(rows)
        assert "q29?" in joined and "a29." in joined

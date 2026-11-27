"""The terminal UI in isolation: state line, captions, no fabricated text.

The UI is pure rendering: the wiring feeds it session events and frames,
and it renders in place on a terminal or as plain lines when piped. These
tests drive both renderings through the same sequences a session produces,
and the pipecat_mic fixture keeps the example modules importable the same
way test_mic_example.py does.
"""

import io
import sys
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
        term.on_caption_error("captions: STT session stalled; captions degraded")
        term.on_session_ended("60s limit reached, ending")
        out = stream.getvalue()
        assert "\x1b" not in out
        assert "captions: STT session stalled; captions degraded" in out
        assert "session: 60s limit reached, ending" in out

    def test_caption_lanes_are_named_in_errors(self, terminal_ui):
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
        # the cursor-up escape — with the ready status.
        assert "\x1b[2A" in first
        assert "Ready — speak now" in first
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
        assert "Ready — speak now" in stream.getvalue()

    def test_ready_waits_for_the_backend(self, terminal_ui):
        stream = io.StringIO()
        term = terminal_ui.VoiceTerminal(stream=stream, is_tty=True)
        term.on_mic_streaming()
        assert "Ready — speak now" not in stream.getvalue()
        assert "Connecting…" in stream.getvalue()


class _Screen:
    """A terminal grid, just enough for the UI's escapes: cursor-up,
    erase-line, and carriage return, with styling ignored."""

    def __init__(self):
        self.rows = [""]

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
        assert joined.count("Ready — speak now") == 0  # superseded long ago
        assert rows[-1] == "60s session limit  ·  Ctrl+C to exit"
        assert "○  Session ended" in rows[-2]

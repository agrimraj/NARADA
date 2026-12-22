"""Engine tests with stand-ins: no microphone, models, network or keys.

Run:  python -m unittest tests.test_engine -v
"""

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

# Stand-ins for hardware and model modules, only while the engine is imported.
_stubs = {
    "sounddevice": types.SimpleNamespace(InputStream=None),
    "speech.speech_to_text": types.SimpleNamespace(transcribe_audio=None),
    "intelligence.llm": types.SimpleNamespace(generate_question=None),
}
with mock.patch.dict(sys.modules, _stubs):
    from audio import continuous_listen as engine

TEXT = "tell me about your trip"

TWO_SPEAKERS = {
    "speakers": ["SPEAKER_00", "SPEAKER_01"],
    "segments": [
        {"start": -3.0, "end": -1.0, "speaker": "SPEAKER_00"},
        {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_01"},
    ],
    "speaker_embeddings": {
        "SPEAKER_00": [1.0, 0.0],
        "SPEAKER_01": [0.0, 1.0],
    },
}


class FakeMic:
    """First stream is calibration; later streams speak one utterance."""

    def __init__(self, fail=False):
        self.opened = 0
        self.fail = fail

    def __call__(self, **kwargs):
        self.opened += 1
        speech = 20 if self.opened > 1 else 0
        if self.fail and self.opened > 1:
            raise OSError("device unplugged")

        class Stream:
            count = 0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, size):
                self.count += 1
                time.sleep(0.001)
                level = 5000 if self.count <= speech else 0
                return np.full((size, 1), level, dtype=np.int16), False

        return Stream()


class EngineTests(unittest.TestCase):

    def setUp(self):
        folder = pathlib.Path(tempfile.mkdtemp())
        self.worker = mock.Mock()
        self.events = []
        self.stop = threading.Event()
        self.patch("AUDIO_DIR", folder)
        self.patch("SESSION_FILE", folder / "session.wav")
        self.patch("LATEST_TURN_FILE", folder / "turn.wav")
        self.patch("sd", types.SimpleNamespace(InputStream=FakeMic()))
        self.patch("transcribe_audio", lambda path: TEXT)
        self.patch("generate_question", lambda *a, **k: "Where next?")
        self.patch("diarize_session", lambda worker: TWO_SPEAKERS)
        self.patch("start_diarization_worker", lambda: self.worker)
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def patch(self, name, value):
        patcher = mock.patch.object(engine, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_session(self, stop_on, **kwargs):
        """Run a whole session, stopping when stop_on(event) is true."""

        def on_event(event):
            json.dumps(event)
            self.events.append(event)
            if stop_on(event):
                self.stop.set()

        watchdog = threading.Timer(10, self.stop.set)
        watchdog.start()
        self.addCleanup(watchdog.cancel)
        engine.listen_continuously(self.stop, on_event, **kwargs)

    def of(self, event_type):
        return [e for e in self.events if e["type"] == event_type]

    def states(self):
        return [e["state"] for e in self.of("session_state")]

    def test_full_session_events_and_cleanup(self):
        chosen = []

        def select(speakers, stop_event):
            chosen.append(speakers)
            return "SPEAKER_00"

        self.run_session(
            lambda e: e["type"] == "suggestion", select_speaker=select
        )

        self.assertEqual(chosen, [["SPEAKER_00", "SPEAKER_01"]])
        self.assertEqual(
            self.states(),
            ["starting", "calibrating", "listening", "stopping", "stopped"],
        )
        self.assertEqual(
            [e["status"] for e in self.of("speaker_selection")],
            ["required", "resolved"],
        )
        turn = self.of("turn")[0]
        self.assertEqual(
            (turn["role"], turn["text"], turn["experimental"]),
            ("OTHER", TEXT, True),
        )
        self.assertEqual(self.of("suggestion")[0]["turn_id"], 1)
        self.worker.terminate.assert_called_once()

    def test_default_selector_still_uses_input(self):
        with mock.patch("builtins.input", return_value="1") as prompt:
            self.run_session(lambda e: e["type"] == "turn")

        prompt.assert_called_once()
        self.assertEqual(self.of("turn")[0]["role"], "OTHER")

    def test_skipped_selection_keeps_turn_as_unknown(self):
        self.run_session(
            lambda e: e["type"] == "turn",
            select_speaker=lambda speakers, stop: None,
        )

        self.assertEqual(self.of("turn")[0]["role"], "UNKNOWN")
        self.assertEqual(self.of("speaker_selection")[-1]["status"], "skipped")

    def test_failing_selector_keeps_turn(self):
        def select(speakers, stop):
            raise RuntimeError("ui closed")

        self.run_session(
            lambda e: e["type"] == "turn", select_speaker=select
        )

        self.assertEqual(self.of("turn")[0]["text"], TEXT)
        self.assertEqual(self.of("error")[0]["source"], "identification")

    def test_diarization_failure_keeps_transcript(self):
        def broken(worker):
            raise RuntimeError("worker died")

        self.patch("diarize_session", broken)
        self.run_session(lambda e: e["type"] == "turn")

        turn = self.of("turn")[0]
        self.assertEqual(
            (turn["text"], turn["role"], turn["speaker"]),
            (TEXT, "UNKNOWN", None),
        )
        self.assertEqual(self.of("error")[0]["source"], "diarization")
        self.assertEqual(self.of("suggestion"), [])

    def test_stop_from_another_thread_while_idle(self):
        self.patch("transcribe_audio", lambda path: None)
        timer = threading.Timer(0.3, self.stop.set)
        timer.start()
        before = threading.active_count()
        self.run_session(lambda e: False)

        self.assertEqual(self.states()[-1], "stopped")
        self.assertLessEqual(threading.active_count(), before + 2)
        self.worker.terminate.assert_called_once()

    def test_already_stopped_starts_nothing(self):
        self.stop.set()
        self.run_session(lambda e: False)

        self.assertEqual(self.states(), ["starting", "stopping", "stopped"])
        self.worker.terminate.assert_not_called()

    def test_microphone_error_ends_session(self):
        self.patch(
            "sd", types.SimpleNamespace(InputStream=FakeMic(fail=True))
        )
        self.run_session(lambda e: False)

        self.assertTrue(self.of("error")[0]["fatal"])
        self.assertEqual(self.states()[-1], "stopped")

    def test_calibration_failure_still_stops_worker(self):
        def no_device(**kwargs):
            raise OSError("no input device")

        self.patch("sd", types.SimpleNamespace(InputStream=no_device))
        with self.assertRaises(OSError):
            self.run_session(lambda e: False)

        self.worker.terminate.assert_called_once()
        self.assertEqual(self.states()[-1], "stopped")

    def test_broken_callback_does_not_crash(self):
        def bad(event):
            if event["type"] == "turn":
                self.stop.set()
            raise ValueError("bad listener")

        watchdog = threading.Timer(10, self.stop.set)
        watchdog.start()
        self.addCleanup(watchdog.cancel)
        engine.listen_continuously(
            self.stop, bad, lambda speakers, stop: "SPEAKER_00"
        )

        self.worker.terminate.assert_called_once()

    def test_second_concurrent_session_is_rejected(self):
        other_stop = threading.Event()
        rejected = []

        def stop_on(event):
            if event["type"] != "turn":
                return False
            try:
                engine.listen_continuously(other_stop)
            except RuntimeError:
                rejected.append(True)
            return True

        self.run_session(stop_on, select_speaker=lambda s, e: "SPEAKER_00")

        self.assertEqual(rejected, [True])
        self.assertFalse(other_stop.is_set())
        self.assertEqual(self.states().count("starting"), 1)

    def test_two_sequential_sessions_do_not_share_state(self):
        prompts, selections = [], []
        self.patch(
            "generate_question",
            lambda text, **k: prompts.append(text) or "Where next?",
        )

        def select(speakers, stop):
            selections.append(speakers)
            return "SPEAKER_00"

        for _ in range(2):
            self.events = []
            self.stop = threading.Event()
            self.patch("sd", types.SimpleNamespace(InputStream=FakeMic()))
            self.run_session(
                lambda e: e["type"] == "suggestion", select_speaker=select
            )
            self.assertEqual([e["turn_id"] for e in self.of("turn")], [1])
            self.assertEqual(self.states()[-1], "stopped")

        self.assertEqual(len(selections), 2)
        self.assertEqual(prompts, [f"OTHER: {TEXT}"] * 2)

    def test_lock_is_released_after_a_failed_session(self):
        good = engine.start_diarization_worker
        self.patch(
            "start_diarization_worker",
            mock.Mock(side_effect=RuntimeError("no worker")),
        )
        with self.assertRaises(RuntimeError):
            self.run_session(lambda e: False)

        self.patch("start_diarization_worker", good)
        self.events = []
        self.stop = threading.Event()
        self.run_session(lambda e: e["type"] == "turn",
                         select_speaker=lambda s, e: None)

        self.assertEqual(len(self.of("turn")), 1)

    def finish_suggestion_after_stop(self, outcome):
        release = threading.Event()
        self.addCleanup(release.set)
        thread = []

        def slow(*args, **kwargs):
            thread.append(threading.current_thread())
            self.stop.set()
            release.wait(10)
            return outcome()

        self.patch("generate_question", slow)
        self.run_session(
            lambda e: False, select_speaker=lambda s, e: "SPEAKER_00"
        )

        # The session has returned while the call is still in flight.
        self.assertTrue(thread[0].is_alive())
        delivered = list(self.events)
        release.set()
        thread[0].join(5)

        self.assertFalse(thread[0].is_alive())
        self.assertEqual(self.events, delivered)
        self.assertEqual(self.states()[-1], "stopped")

    def test_late_suggestion_is_dropped(self):
        self.finish_suggestion_after_stop(lambda: "too late")

    def test_late_suggestion_error_is_dropped(self):
        def fail():
            raise RuntimeError("late failure")

        self.finish_suggestion_after_stop(fail)

    def test_stopped_is_delivered_before_next_session_can_start(self):
        log = []
        real_lock = threading.Lock()

        def record(name):
            def on_event(event):
                if event["type"] == "session_state":
                    log.append((name, event["state"]))
            return on_event

        class EagerLock:
            """Starts another session the instant the lock is released."""
            started = False

            def acquire(self, blocking=True):
                return real_lock.acquire(blocking=blocking)

            def release(self):
                real_lock.release()
                if not self.started:
                    self.started = True
                    stopped = threading.Event()
                    stopped.set()
                    engine.listen_continuously(stopped, record("second"))

        self.patch("_session_lock", EagerLock())
        self.stop.set()
        engine.listen_continuously(self.stop, record("first"))

        self.assertLess(
            log.index(("first", "stopped")),
            log.index(("second", "starting")),
        )

    def test_stuck_capture_thread_blocks_next_session(self):
        release = threading.Event()
        self.addCleanup(release.set)
        stop = self.stop
        readers = []

        class StuckMic(FakeMic):
            def __call__(self, **kwargs):
                stream = super().__call__(**kwargs)
                if self.opened > 1:
                    def read(size):
                        readers.append(threading.current_thread())
                        stop.set()
                        release.wait(10)
                        return np.zeros((size, 1), dtype=np.int16), False
                    stream.read = read
                return stream

        self.patch("sd", types.SimpleNamespace(InputStream=StuckMic()))
        self.run_session(lambda e: False)

        self.assertTrue(readers[0].is_alive())
        self.assertEqual(
            [(e["source"], e["fatal"]) for e in self.of("error")],
            [("microphone", True)],
        )
        self.assertEqual(self.events[-1]["state"], "stopped")

        other_stop, other_events = threading.Event(), []
        with self.assertRaisesRegex(RuntimeError, "still running"):
            engine.listen_continuously(other_stop, other_events.append)
        self.assertEqual(other_events, [])
        self.assertFalse(other_stop.is_set())

        # Once the old thread exits, sessions can start again.
        release.set()
        readers[0].join(5)
        self.events, self.stop = [], threading.Event()
        self.patch("sd", types.SimpleNamespace(InputStream=FakeMic()))
        self.run_session(
            lambda e: e["type"] == "turn", select_speaker=lambda s, e: None
        )
        self.assertEqual(len(self.of("turn")), 1)


if __name__ == "__main__":
    unittest.main()

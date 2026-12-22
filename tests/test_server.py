"""API tests with stand-ins: no microphone, models, network or keys.

Run:  python -m unittest tests.test_server -v
"""

import contextlib
import io
import logging
import pathlib
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from server.app import create_app
from tests.test_engine import TEXT, TWO_SPEAKERS, FakeMic, engine

logging.getLogger("narada.server").setLevel(logging.CRITICAL)
LABELS = ["SPEAKER_00", "SPEAKER_01"]


def event(on_event, kind, **data):
    on_event({"type": kind, "timestamp": time.time(), **data})


def state(on_event, name):
    event(on_event, "session_state", state=name)


def idle_engine(stop, on_event, select):
    state(on_event, "starting")
    state(on_event, "listening")
    stop.wait(10)
    state(on_event, "stopping")
    state(on_event, "stopped")


class Base(unittest.TestCase):

    def client(self, run_engine, **options):
        context = TestClient(
            create_app(run_engine, **options), base_url="http://127.0.0.1"
        )
        client = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        return client

    def connect(self, client, **kwargs):
        context = client.websocket_connect(
            "ws://127.0.0.1/api/events", **kwargs
        )
        socket = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        return socket

    def until(self, socket, **match):
        seen = []
        while True:
            message = socket.receive_json()
            seen.append(message)
            if all(message.get(k) == v for k, v in match.items()):
                return message, seen

    def wait_for(self, client, check):
        deadline = time.time() + 5
        while time.time() < deadline:
            status = client.get("/api/session").json()
            if check(status):
                return status
            time.sleep(0.02)
        self.fail(f"timed out: {status}")


class ManagerTests(Base):

    def test_start_status_stop(self):
        client = self.client(idle_engine)
        socket = self.connect(client)
        self.assertEqual(socket.receive_json()["state"], "idle")

        response = client.post("/api/session/start")
        self.assertEqual(response.status_code, 202)
        session_id = response.json()["session_id"]
        self.assertEqual(
            client.post("/api/session/start").status_code, 409
        )
        self.assertEqual(
            client.post("/api/session/stop",
                        json={"session_id": "old"}).status_code, 409
        )
        self.assertEqual(
            client.post("/api/session/stop").status_code, 202
        )
        _, seen = self.until(socket, state="stopped")
        self.assertEqual(
            [m["state"] for m in seen],
            ["starting", "listening", "stopping", "stopped"],
        )
        self.assertEqual([m["seq"] for m in seen], [1, 2, 3, 4])
        self.assertEqual({m["session_id"] for m in seen}, {session_id})
        self.assertEqual(
            client.post("/api/session/stop").status_code, 200
        )

    def test_no_restart_until_thread_has_ended(self):
        release = threading.Event()
        self.addCleanup(release.set)

        def slow_exit(stop, on_event, select):
            state(on_event, "starting")
            stop.wait(10)
            state(on_event, "stopped")
            release.wait(10)  # engine said stopped; thread still alive

        client = self.client(slow_exit)
        client.post("/api/session/start")
        client.post("/api/session/stop")
        time.sleep(0.1)

        status = client.get("/api/session").json()
        self.assertEqual((status["state"], status["active"]),
                         ("stopping", True))
        self.assertEqual(
            client.post("/api/session/start").status_code, 409
        )
        release.set()
        self.wait_for(client, lambda s: not s["active"])
        self.assertEqual(
            client.post("/api/session/start").status_code, 202
        )

    def test_refused_start_is_409(self):
        def refuse(stop, on_event, select):
            raise RuntimeError("capture is still running.")

        client = self.client(refuse)
        response = client.post("/api/session/start")

        self.assertEqual(response.status_code, 409)
        self.assertIn("still running", response.json()["detail"])
        self.assertFalse(client.get("/api/session").json()["active"])

    def test_engine_crash_is_reported_without_details(self):
        def crash(stop, on_event, select):
            state(on_event, "starting")
            event(on_event, "error", source="session", fatal=True,
                  message=r"C:\private\path")
            raise OSError(r"C:\private\path")

        client = self.client(crash)
        socket = self.connect(client)
        socket.receive_json()
        client.post("/api/session/start")
        _, seen = self.until(socket, state="stopped")

        self.assertNotIn("private", str(seen))
        status = client.get("/api/session").json()
        self.assertEqual(status["last_error"],
                         "The listening session failed.")
        self.assertFalse(status["active"])

    def test_late_event_from_old_session_is_dropped(self):
        callbacks = []

        def runner(stop, on_event, select):
            callbacks.append(on_event)
            idle_engine(stop, on_event, select)

        client = self.client(runner)
        client.post("/api/session/start")
        client.post("/api/session/stop")
        self.wait_for(client, lambda s: not s["active"])
        client.post("/api/session/start")
        event(callbacks[0], "suggestion", turn_id=1, text="stale")
        time.sleep(0.1)

        snapshot = self.connect(client).receive_json()
        self.assertNotIn("stale", str(snapshot))

    def selection_engine(self, answers):
        def run(stop, on_event, select):
            state(on_event, "starting")
            event(on_event, "speaker_selection", status="required",
                  speakers=LABELS, selected=None, experimental=True)
            answers.append(select(LABELS, stop))
            stop.wait(10)

        return run

    def test_speaker_selection_does_not_block_api(self):
        answers = []
        client = self.client(self.selection_engine(answers))
        socket = self.connect(client)
        socket.receive_json()
        session_id = client.post("/api/session/start").json()["session_id"]
        required, _ = self.until(socket, status="required")

        # The engine thread is waiting; the API still answers.
        pending = client.get("/api/session").json()["pending_selection"]
        self.assertEqual(pending["speakers"], LABELS)

        body = {"session_id": session_id,
                "selection_id": required["selection_id"],
                "speaker": "NOBODY"}
        url = "/api/session/speaker"
        self.assertEqual(client.post(url, json=body).status_code, 422)
        body["speaker"] = "SPEAKER_01"
        self.assertEqual(client.post(url, json=body).status_code, 200)
        self.assertEqual(client.post(url, json=body).status_code, 409)
        client.post("/api/session/stop")
        self.wait_for(client, lambda s: not s["active"])
        self.assertEqual(answers, ["SPEAKER_01"])

    def test_selection_ends_on_timeout_and_on_stop(self):
        for timeout, stop_it in ((0.2, False), (30, True)):
            answers = []
            client = self.client(
                self.selection_engine(answers), selection_timeout=timeout
            )
            client.post("/api/session/start")
            if stop_it:
                client.post("/api/session/stop")
            self.wait_for(client, lambda s: s["pending_selection"] is None)
            client.post("/api/session/stop")
            self.wait_for(client, lambda s: not s["active"])
            self.assertEqual(answers, [None])

    def test_disconnect_and_reconnect_then_auto_stop(self):
        client = self.client(idle_engine, orphan_timeout=0.5)

        with client.websocket_connect("ws://127.0.0.1/api/events") as first:
            first.receive_json()
            client.post("/api/session/start")
            self.until(first, state="listening")

        with client.websocket_connect("ws://127.0.0.1/api/events") as again:
            snapshot = again.receive_json()
            self.assertEqual(len(snapshot["events"]), 2)
            time.sleep(0.7)
            self.assertTrue(client.get("/api/session").json()["active"])

        self.wait_for(client, lambda s: not s["active"])

    def test_foreign_origin_and_host_are_rejected(self):
        client = self.client(idle_engine)
        bad = {"origin": "https://evil.example"}

        self.assertEqual(
            client.post("/api/session/start", headers=bad).status_code, 403
        )
        self.assertFalse(client.get("/api/session").json()["active"])
        self.assertEqual(
            client.get("/api/session",
                       headers={"host": "evil.example"}).status_code, 400
        )
        with self.assertRaises(WebSocketDisconnect):
            with client.websocket_connect(
                "ws://127.0.0.1/api/events", headers=bad
            ) as socket:
                socket.receive_json()

    def test_server_shutdown_stops_engine(self):
        ended = threading.Event()

        def runner(*args):
            idle_engine(*args)
            ended.set()

        with TestClient(create_app(runner),
                        base_url="http://127.0.0.1") as client:
            client.post("/api/session/start")

        self.assertTrue(ended.is_set())


class RealEngineTests(Base):
    """The real engine behind the API, with fake hardware and models."""

    def setUp(self):
        folder = pathlib.Path(tempfile.mkdtemp())
        replacements = {
            "AUDIO_DIR": folder,
            "SESSION_FILE": folder / "session.wav",
            "LATEST_TURN_FILE": folder / "turn.wav",
            "transcribe_audio": lambda path: TEXT,
            "generate_question": lambda *a, **k: "Where next?",
            "diarize_session": lambda worker: TWO_SPEAKERS,
            "start_diarization_worker": mock.Mock,
        }
        for name, value in replacements.items():
            patcher = mock.patch.object(engine, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def test_two_full_sessions_over_the_api(self):
        client = self.client(engine.listen_continuously)
        socket = self.connect(client)
        socket.receive_json()

        for _ in range(2):
            patcher = mock.patch.object(
                engine, "sd", types.SimpleNamespace(InputStream=FakeMic())
            )
            patcher.start()
            self.addCleanup(patcher.stop)
            response = client.post("/api/session/start")
            self.assertEqual(response.status_code, 202)
            required, _ = self.until(socket, status="required")
            client.post("/api/session/speaker", json={
                "session_id": required["session_id"],
                "selection_id": required["selection_id"],
                "speaker": "SPEAKER_00",
            })
            _, seen = self.until(socket, type="suggestion")
            turn = next(m for m in seen if m["type"] == "turn")
            self.assertEqual((turn["role"], turn["text"]), ("OTHER", TEXT))
            client.post("/api/session/stop")
            self.until(socket, state="stopped")


if __name__ == "__main__":
    unittest.main()

"""Owns the single engine session and bridges its thread to asyncio.

Everything except _run, _from_engine and _select runs on the event loop, so
session state needs no locking.
"""

import asyncio
import logging
import threading
import time
import uuid
from collections import deque

log = logging.getLogger("narada.server")

CLIENT_QUEUE_SIZE = 500
ERROR_MESSAGES = {
    "microphone": "Microphone problem.",
    "transcription": "Transcription failed for one turn.",
    "diarization": "Speaker detection failed for one turn.",
    "identification": "Speaker identification failed for one turn.",
    "suggestion": "Could not produce a suggestion.",
    "processing": "One turn could not be processed.",
    "session": "The listening session failed.",
}


class Conflict(Exception):
    pass


class Choice:
    """One pending speaker selection, answered from the event loop."""

    def __init__(self, speakers):
        self.id = uuid.uuid4().hex
        self.speakers = list(speakers)
        self.value = None
        self.closed = False
        self.done = threading.Event()
        self.lock = threading.Lock()


class Session:

    def __init__(self, history_size):
        self.id = uuid.uuid4().hex
        self.stop_event = threading.Event()
        self.stop_requested = False
        self.thread = None
        self.started = None
        self.choice = None
        self.seq = 0
        self.history = deque(maxlen=history_size)


class SessionManager:

    def __init__(self, run_engine, selection_timeout=60.0,
                 orphan_timeout=30.0, history_size=200):
        self.run_engine = run_engine
        self.selection_timeout = selection_timeout
        self.orphan_timeout = orphan_timeout  # None: never auto-stop
        self.history_size = history_size
        self.state = "idle"
        self.last_error = None
        self.session = None      # non-None while the engine thread exists
        self._shown = None       # latest session that actually started
        self._clients = set()
        self._orphan_timer = None

    # ---- commands (event loop) ---------------------------------------

    async def start(self):
        if self.session is not None:
            raise Conflict("A session is already active.")

        loop = asyncio.get_running_loop()
        session = Session(self.history_size)
        session.started = loop.create_future()
        session.thread = threading.Thread(
            target=self._run, args=(session, loop),
            name="narada-engine", daemon=True,
        )
        self.session = session
        session.thread.start()

        # Resolves on the engine's first event, or fails if it refuses.
        await asyncio.shield(session.started)

        return self.status()

    def stop(self, session_id=None):
        """Request a stop. Returns False if nothing is running."""
        session = self.session

        if session is None:
            return False

        if session_id is not None and session_id != session.id:
            raise Conflict("That session is no longer active.")

        if not session.stop_requested:
            session.stop_requested = True
            session.stop_event.set()
            self.state = "stopping"

        return True

    def answer_selection(self, session_id, selection_id, speaker):
        session = self.session
        choice = session.choice if session else None

        if (choice is None or session.id != session_id
                or choice.id != selection_id or session.stop_requested):
            raise Conflict("No such pending speaker selection.")

        with choice.lock:
            if choice.closed or choice.done.is_set():
                raise Conflict("That selection is already closed.")

            if speaker is not None and speaker not in choice.speakers:
                raise ValueError("Unknown speaker label.")

            choice.value = speaker
            choice.done.set()

    async def shutdown(self, timeout=30.0):
        session = self.session

        if session is None:
            return

        self.stop()
        await asyncio.to_thread(session.thread.join, timeout)

        if session.thread.is_alive():
            log.error("Engine thread did not stop within %ss", timeout)

    # ---- state for clients -------------------------------------------

    def status(self):
        shown = self.session or self._shown
        return {
            "session_id": shown.id if shown else None,
            "state": self.state,
            "active": self.session is not None,
            "pending_selection": self._pending_selection(),
            "last_error": self.last_error,
        }

    def snapshot(self):
        history = list(self._shown.history) if self._shown else []
        return {"type": "snapshot", **self.status(), "events": history}

    def _pending_selection(self):
        session = self.session

        if session is None or session.stop_requested:
            return None

        choice = session.choice

        if choice is None or choice.closed or choice.done.is_set():
            return None

        return {"selection_id": choice.id, "speakers": choice.speakers}

    # ---- clients -----------------------------------------------------

    def add_client(self):
        client = asyncio.Queue(maxsize=CLIENT_QUEUE_SIZE)
        self._clients.add(client)
        self._cancel_orphan_timer()
        return client

    def remove_client(self, client):
        self._clients.discard(client)

        if not self._clients and self.session is not None:
            self._arm_orphan_timer()

    def _arm_orphan_timer(self):
        """The microphone should not stay on with nobody watching."""
        self._cancel_orphan_timer()

        if self.orphan_timeout is not None:
            self._orphan_timer = asyncio.get_running_loop().call_later(
                self.orphan_timeout, self._stop_orphan, self.session
            )

    def _cancel_orphan_timer(self):
        if self._orphan_timer is not None:
            self._orphan_timer.cancel()
            self._orphan_timer = None

    def _stop_orphan(self, session):
        if session is self.session and not self._clients:
            log.warning("No clients connected; stopping the session.")
            self.stop()

    # ---- engine thread -----------------------------------------------

    def _run(self, session, loop):
        failure = None

        try:
            self.run_engine(
                session.stop_event,
                lambda event: self._from_engine(session, loop, event),
                lambda speakers, stop: self._select(session, speakers, stop),
            )

        except BaseException as error:
            failure = error
            log.exception("Engine session ended with an error")

        finally:
            self._post(loop, self._finished, session, failure)

    def _from_engine(self, session, loop, event):
        event = dict(event)

        if event["type"] == "speaker_selection":
            # "required" arrives just before select_speaker is called, on
            # the same thread, so the slot exists before anyone can answer.
            if event["status"] == "required":
                session.choice = Choice(event["speakers"])

            event["selection_id"] = session.choice.id

        elif event["type"] == "error":
            # Raw messages can contain local paths. Log them only here.
            log.error("%s: %s", event["source"], event["message"])
            event["message"] = ERROR_MESSAGES.get(
                event["source"], "Engine error."
            )

        self._post(loop, self._handle, session, event)

    def _select(self, session, speakers, stop_event):
        choice = session.choice

        if choice is None or choice.speakers != list(speakers):
            return None

        deadline = time.monotonic() + self.selection_timeout

        while not stop_event.is_set() and time.monotonic() < deadline:
            if choice.done.wait(0.1):
                break

        with choice.lock:
            choice.closed = True
            return None if stop_event.is_set() else choice.value

    @staticmethod
    def _post(loop, callback, *args):
        try:
            loop.call_soon_threadsafe(callback, *args)

        except RuntimeError:
            log.debug("Event loop closed; dropping a late callback")

    # ---- engine results (event loop) ---------------------------------

    def _handle(self, session, event):
        if session is not self.session:
            return

        if not session.started.done():
            self._shown = session
            self.last_error = None
            session.started.set_result(None)

            if not self._clients:
                self._arm_orphan_timer()

        if event["type"] == "session_state":
            # "stopped" is published once the thread has really ended.
            if event["state"] == "stopped":
                return

            if session.stop_requested and event["state"] != "stopping":
                return

            self.state = event["state"]

        elif event["type"] == "error" and event["fatal"]:
            self.last_error = event["message"]

        self._publish(session, event)

    def _finished(self, session, failure):
        if session is not self.session:
            return

        # This callback was the thread's last action, so this is immediate.
        session.thread.join()
        self.session = None
        self._cancel_orphan_timer()

        if not session.started.done():
            # Refused before doing anything, e.g. microphone still held.
            self.state = "stopped" if self._shown else "idle"
            reason = str(failure) if isinstance(failure, RuntimeError) else (
                "The engine could not start."
            )
            session.started.set_exception(Conflict(reason))
            return

        if failure is not None:
            self.last_error = ERROR_MESSAGES["session"]

        self.state = "stopped"
        self._publish(session, {
            "type": "session_state",
            "timestamp": time.time(),
            "state": "stopped",
        })

    def _publish(self, session, event):
        session.seq += 1
        message = {**event, "session_id": session.id, "seq": session.seq}
        session.history.append(message)

        for client in list(self._clients):
            try:
                client.put_nowait(message)

            except asyncio.QueueFull:
                # Too slow: close it; it can reconnect for a snapshot.
                self.remove_client(client)

                while not client.empty():
                    client.get_nowait()

                client.put_nowait(None)

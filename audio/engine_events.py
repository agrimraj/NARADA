"""Structured events emitted by the NARADA engine.

Every event is a JSON-serialisable dict with "type" and "timestamp".
Events come from several threads (capture, processing, suggestion), so a
callback must be thread-safe and should return quickly.
"""

import threading
import time

SESSION_STATE = "session_state"          # state
TURN = "turn"                            # turn_id, role, speaker, text, experimental
SPEAKER_SELECTION = "speaker_selection"  # status, speakers, selected, experimental
SUGGESTION = "suggestion"                # turn_id, text
ERROR = "error"                          # source, message, fatal


class SessionEvents:
    """One session's event channel. Nothing is delivered after "stopped".

    Threads that outlive their session (a slow Gemini call) still hold this
    object, so their late events are dropped. Delivery is serialised, which
    keeps a late event from overtaking "stopped".
    """

    def __init__(self, on_event):
        self._on_event = on_event
        self._lock = threading.RLock()
        self._closed = False

    def __call__(self, event):
        with self._lock:
            if self._closed or self._on_event is None:
                return

            if (event["type"] == SESSION_STATE
                    and event["state"] == "stopped"):
                self._closed = True

            self._on_event(event)


def emit(on_event, event_type, **data):
    """Deliver an event. A failing callback never stops the engine."""
    if on_event is None:
        return

    try:
        on_event({"type": event_type, "timestamp": time.time(), **data})

    except Exception as error:
        print(f"[EVENT CALLBACK ERROR] {event_type}: {error}")

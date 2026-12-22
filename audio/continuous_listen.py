import json
import queue
import subprocess
import threading
import time

from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
from concurrent.futures import ThreadPoolExecutor
from speech.speech_to_text import transcribe_audio
from intelligence.llm import generate_question
from audio.engine_events import (
    ERROR, SESSION_STATE, SPEAKER_SELECTION, SUGGESTION, TURN,
    SessionEvents, emit
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

SAMPLE_RATE = 16000
BLOCK_SIZE = 1024

SILENCE_DURATION = 0.8
MAX_UTTERANCE_DURATION = 20
SESSION_GAP = 0.25

turn_executor = ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="narada-processing"
)

MAX_HISTORY_MESSAGES = 20

AUDIO_DIR = PROJECT_DIR / "audio" / "live_sessions"

SESSION_FILE = AUDIO_DIR / "current_session.wav"
LATEST_TURN_FILE = AUDIO_DIR / "latest_turn.wav"

DIARIZATION_PYTHON = (
    PROJECT_DIR / ".venv-diarization" / "Scripts" / "python.exe"
)

DIARIZATION_WORKER = (
    PROJECT_DIR / "experiments" / "diarization" / "live_worker.py"
)

FILLER_PHRASES = {
    "thank you", "thanks", "okay", "ok",
    "yeah", "yes", "no", "hmm", "uh",
    "um", "right", "got it"
}


# ============================================================
# TEXT UTILITIES
# ============================================================
def timed_call(label, function, *args, **kwargs):

    start = time.perf_counter()

    try:
        return function(*args, **kwargs)

    finally:
        elapsed = time.perf_counter() - start

        print(
            f"\n[TIMING] {label}: "
            f"{elapsed:.2f} seconds"
        )




def is_meaningful(text):

    cleaned = text.lower().strip(" .,!?\n")

    if cleaned in FILLER_PHRASES:
        return False

    return len(cleaned.split()) >= 2


def build_conversation(history):

    messages = history[-MAX_HISTORY_MESSAGES:]

    return "\n".join(
        f"{item['role']}: {item['text']}"
        for item in messages
    )


# ============================================================
# AUDIO UTILITIES
# ============================================================

def save_session_audio(audio):

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    wav.write(
        str(SESSION_FILE),
        SAMPLE_RATE,
        audio.astype(np.int16)
    )


def capture_audio(audio_queue, stop_event, threshold, on_event=None):

    silence_limit = int(
        SILENCE_DURATION * SAMPLE_RATE / BLOCK_SIZE
    )

    pre_roll = deque(maxlen=5)

    try:

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=BLOCK_SIZE
        ) as stream:

            print("\nMicrophone capture started.")
            print("NARADA is continuously listening.")
            emit(on_event, SESSION_STATE, state="listening")

            while not stop_event.is_set():

                audio_chunks = []

                # Wait for speech.
                while not stop_event.is_set():

                    frame, overflowed = stream.read(BLOCK_SIZE)

                    volume = np.sqrt(
                        np.mean(frame.astype(np.float32) ** 2)
                    )

                    pre_roll.append(frame.copy())

                    if volume > threshold:

                        audio_chunks.extend(
                            list(pre_roll)
                        )

                        break

                if stop_event.is_set():
                    break

                silence_blocks = 0
                started_at = time.time()

                # Capture until silence or maximum duration.
                while not stop_event.is_set():

                    if (
                        time.time() - started_at
                        >= MAX_UTTERANCE_DURATION
                    ):
                        break

                    frame, overflowed = stream.read(BLOCK_SIZE)

                    audio_chunks.append(frame.copy())

                    volume = np.sqrt(
                        np.mean(frame.astype(np.float32) ** 2)
                    )

                    if volume < threshold:
                        silence_blocks += 1
                    else:
                        silence_blocks = 0

                    if silence_blocks >= silence_limit:
                        break

                if audio_chunks:

                    complete_audio = np.concatenate(
                        audio_chunks,
                        axis=0
                    )

                    audio_queue.put(complete_audio)

    except Exception as error:

        print("\nMicrophone error:", error)

        emit(on_event, ERROR, source="microphone",
             message=str(error), fatal=True)

        stop_event.set()


# ============================================================
# DIARIZATION WORKER
# ============================================================

def start_diarization_worker():

    if not DIARIZATION_PYTHON.exists():

        raise FileNotFoundError(
            f"Diarization Python not found: {DIARIZATION_PYTHON}"
        )

    if not DIARIZATION_WORKER.exists():

        raise FileNotFoundError(
            f"Diarization worker not found: {DIARIZATION_WORKER}"
        )

    worker = subprocess.Popen(

        [
            str(DIARIZATION_PYTHON),
            "-u",
            str(DIARIZATION_WORKER)
        ],

        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
        cwd=str(PROJECT_DIR)
    )

    ready = worker.stdout.readline().strip()

    if ready != "NARADA_DIARIZATION_READY":

        worker.terminate()

        raise RuntimeError(
            "Diarization worker failed to initialise."
        )

    print("Speaker recognition model ready.")

    return worker


def diarize_session(worker):

    request = {
        "audio_path": str(SESSION_FILE)
    }

    worker.stdin.write(
        json.dumps(request) + "\n"
    )

    worker.stdin.flush()

    response = worker.stdout.readline()

    if not response:

        raise RuntimeError(
            "Diarization worker stopped unexpectedly."
        )

    result = json.loads(response)

    if "error" in result:

        raise RuntimeError(result["error"])

    return result


def identify_latest_speaker(result, start, end):

    scores = {}

    for segment in result["segments"]:

        overlap = max(
            0,
            min(end, segment["end"])
            - max(start, segment["start"])
        )

        if overlap > 0:

            speaker = segment["speaker"]

            scores[speaker] = (
                scores.get(speaker, 0) + overlap
            )

    if not scores:
        return None

    return max(scores, key=scores.get)





# Speaker identification is EXPERIMENTAL: treat USER/OTHER labels as
# best-effort. Events carry this flag so a UI can say so.
SPEAKER_ID_EXPERIMENTAL = True

USER_THRESHOLD = 0.70
OTHER_THRESHOLD = 0.70
MIN_MARGIN = 0.15
MIN_ENROLLMENT_DURATION = 1.5


def normalize_embedding(embedding):
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)

    if not np.all(np.isfinite(vector)):
        return None

    norm = np.linalg.norm(vector)

    if norm < 1e-8:
        return None

    return vector / norm


def speaker_duration(result, speaker):
    duration = 0.0

    for segment in result.get("segments", []):
        if segment["speaker"] == speaker:
            duration += max(
                0.0,
                segment["end"] - segment["start"]
            )

    return duration


def classify_speaker(embedding, identity_state):

    vector = normalize_embedding(embedding)

    if vector is None:
        return "UNKNOWN", {}

    user_profile = identity_state["user_profile"]
    other_profile = identity_state["other_profile"]

    if user_profile is None or other_profile is None:
        return "UNKNOWN", {}

    if vector.shape != user_profile.shape:
        return "UNKNOWN", {}

    if vector.shape != other_profile.shape:
        return "UNKNOWN", {}

    user_similarity = float(np.dot(vector, user_profile))
    other_similarity = float(np.dot(vector, other_profile))

    scores = {
        "USER": user_similarity,
        "OTHER": other_similarity
    }

    best_role = max(scores, key=scores.get)
    best_score = scores[best_role]

    other_score = min(scores.values())
    margin = best_score - other_score

    print(
        f"[IDENTITY] USER similarity: {user_similarity:.4f}"
    )
    print(
        f"[IDENTITY] OTHER similarity: {other_similarity:.4f}"
    )
    print(
        f"[IDENTITY] Confidence margin: {margin:.4f}"
    )

    threshold = (
        USER_THRESHOLD if best_role == "USER"
        else OTHER_THRESHOLD
    )

    if best_score < threshold or margin < MIN_MARGIN:
        return "UNKNOWN", scores

    return best_role, scores


def enroll_speaker_profiles(
    result,
    identity_state,
    select_speaker=None,
    stop_event=None,
    on_event=None
):

    embeddings = result.get("speaker_embeddings", {})

    if len(embeddings) != 2:
        print(
            "[IDENTITY] Enrollment requires exactly "
            "two detected speakers."
        )
        return identity_state

    eligible = {}

    for speaker, embedding in embeddings.items():

        vector = normalize_embedding(embedding)
        if vector is None:
            print(f"[IDENTITY] Invalid embedding: {speaker}")
            continue

        duration = speaker_duration(result, speaker)
        print(
            f"[IDENTITY DEBUG] {speaker}: "
            f"total duration={duration:.2f}s"
        )
        for segment in result.get("segments", []):
            if segment["speaker"] == speaker:
                print(
                    f"    {segment['start']:.2f}s - "
                    f"{segment['end']:.2f}s "
                    f"({segment['end'] - segment['start']:.2f}s)"
                )

        if duration < MIN_ENROLLMENT_DURATION:
            print(
                f"[IDENTITY] Rejected {speaker}: "
                f"only {duration:.2f}s of speech."
            )

            continue
        eligible[speaker] = vector


        print(
            f"[IDENTITY] {speaker}: "
            f"{duration:.2f}s usable speech"
        )

    if len(eligible) != 2:
        print(
            "[IDENTITY] Not enough reliable speech "
            "for both speaker profiles."
        )
        return identity_state

    speakers = list(eligible.keys())

    emit(on_event, SPEAKER_SELECTION, status="required",
         speakers=list(speakers), selected=None,
         experimental=SPEAKER_ID_EXPERIMENTAL)

    selector = select_speaker or map_user_speaker
    user_speaker = selector(list(speakers), stop_event)

    if user_speaker not in speakers:
        print("[IDENTITY] No valid speaker selected. Enrollment skipped.")
        emit(on_event, SPEAKER_SELECTION, status="skipped",
             speakers=list(speakers), selected=None,
             experimental=SPEAKER_ID_EXPERIMENTAL)
        return identity_state

    emit(on_event, SPEAKER_SELECTION, status="resolved",
         speakers=list(speakers), selected=user_speaker,
         experimental=SPEAKER_ID_EXPERIMENTAL)

    other_speaker = next(
        speaker for speaker in speakers
        if speaker != user_speaker
    )

    identity_state["user_profile"] = eligible[user_speaker]
    identity_state["other_profile"] = eligible[other_speaker]

    identity_state["user_samples"] = 1
    identity_state["other_samples"] = 1

    print("\n[IDENTITY] Initial profiles enrolled.")
    print("[IDENTITY] USER:", user_speaker)
    print("[IDENTITY] OTHER:", other_speaker)

    return identity_state



# ============================================================
# SPEAKER MAPPING
# ============================================================

def map_user_speaker(speakers, stop_event=None):
    """Default (command-line) speaker selector. Blocks on input()."""

    print("\nNARADA detected multiple speakers.")
    print("\nSpeaker list:")

    for index, speaker in enumerate(speakers, start=1):
        print(f"{index}. {speaker}")

    while True:

        choice = input(
            "\nEnter your speaker number or label: "
        ).strip().upper()

        # Allow direct speaker labels.
        if choice in speakers:
            return choice

        # Allow numbered selection.
        if choice.isdigit():

            number = int(choice)

            if 1 <= number <= len(speakers):
                return speakers[number - 1]

        print("Invalid selection. Try again.")

# ============================================================
# SUGGESTION QUEUE
# ============================================================

def queue_suggestion(suggestion_queue, conversation, turn_id=None):

    request = {
        "conversation": conversation,
        "turn_id": turn_id,
        "created_at": time.time()
    }

    try:

        suggestion_queue.put_nowait(request)

    except queue.Full:

        # Remove stale pending request.
        try:

            suggestion_queue.get_nowait()
            suggestion_queue.task_done()

        except queue.Empty:
            pass

        try:

            suggestion_queue.put_nowait(request)

        except queue.Full:
            pass


def suggestion_worker(suggestion_queue, stop_event, on_event=None):

    last_suggestion = None

    while not stop_event.is_set():

        try:

            request = suggestion_queue.get(timeout=0.25)

        except queue.Empty:
            continue

        try:

            age = time.time() - request["created_at"]

            if age > 12:

                print(
                    "\n[INTELLIGENCE] Skipping stale request."
                )

                continue

            print(
                "\n[INTELLIGENCE] Generating suggestion in background..."
            )

            suggestion= timed_call(
                "GEMINI",
                generate_question,
                request["conversation"],
                user_speaker="USER"
            )

            # Drop results that arrive after a stop request.
            if not suggestion or stop_event.is_set():
                continue

            suggestion = suggestion.strip()

            if suggestion == "INSUFFICIENT_CONTEXT":
                continue

            if suggestion == last_suggestion:
                continue

            last_suggestion = suggestion

            print("\n")
            print("============================================")
            print("             NARADA SUGGESTION")
            print("============================================")
            print(suggestion)
            print("============================================")

            emit(on_event, SUGGESTION,
                 turn_id=request["turn_id"], text=suggestion)

        except Exception as error:

            print(
                "\nSuggestion worker error:",
                error
            )

            emit(on_event, ERROR, source="suggestion",
                 message=str(error), fatal=False)

        finally:

            suggestion_queue.task_done()


# ============================================================
# CONVERSATION PROCESSING
# ============================================================


def identify_turn(
    result,
    turn_start,
    turn_end,
    identity_state,
    select_speaker,
    stop_event,
    on_event
):
    """Return (local speaker label, role, identity_state)."""

    # --------------------------------------------------------
    # 4. Inspect diarization output.
    # --------------------------------------------------------

    print("\n========== DIARIZATION DEBUG ==========")

    print("Speakers detected:", result.get("speakers", []))

    embeddings = result.get("speaker_embeddings", {})

    print("Embedding speakers:", list(embeddings.keys()))

    for speaker, embedding in embeddings.items():

        print(
            f"{speaker}: "
            f"dimension={len(embedding)}, "
            f"valid={np.all(np.isfinite(embedding))}"
        )

    print("Total segments:", len(result.get("segments", [])))

    print("=======================================\n")

    # --------------------------------------------------------
    # 5. Identify speaker responsible for latest turn.
    # --------------------------------------------------------

    latest_speaker = identify_latest_speaker(
        result,
        turn_start,
        turn_end
    )

    if latest_speaker is None:

        print("[DIARIZATION] Could not identify speaker.")

        return None, "UNKNOWN", identity_state

    print("Detected local speaker:", latest_speaker)

    # --------------------------------------------------------
    # 6. Enroll initial persistent speaker profiles.
    # --------------------------------------------------------

    if (
        identity_state["user_profile"] is None
        or identity_state["other_profile"] is None
    ):

        identity_state = enroll_speaker_profiles(
            result,
            identity_state,
            select_speaker,
            stop_event,
            on_event
        )

    # --------------------------------------------------------
    # 7. Classify using persistent embeddings.
    # --------------------------------------------------------

    latest_embedding = embeddings.get(latest_speaker)

    if latest_embedding is None:

        print("[IDENTITY] Embedding unavailable.")

        role = "UNKNOWN"

    else:

        role, scores = classify_speaker(
            latest_embedding,
            identity_state
        )

    return latest_speaker, role, identity_state


def process_conversation_turn(
    audio,
    worker,
    session_audio,
    history,
    identity_state,
    suggestion_queue,
    select_speaker=None,
    stop_event=None,
    on_event=None,
    turn_id=None
):

    turn_processing_start = time.perf_counter()

    # --------------------------------------------------------
    # 1. Append audio to cumulative session.
    # --------------------------------------------------------

    previous_duration = len(session_audio) / SAMPLE_RATE

    gap = np.zeros(
        int(SESSION_GAP * SAMPLE_RATE),
        dtype=np.int16
    )

    if len(session_audio) == 0:

        updated_session = audio.flatten().astype(np.int16)
        turn_start = 0

    else:

        updated_session = np.concatenate([
            session_audio,
            gap,
            audio.flatten().astype(np.int16)
        ])

        turn_start = previous_duration + SESSION_GAP

    turn_end = turn_start + len(audio) / SAMPLE_RATE

    session_audio = updated_session

    save_session_audio(session_audio)

    # --------------------------------------------------------
    # 2. Save latest turn.
    # --------------------------------------------------------

    wav.write(
        str(LATEST_TURN_FILE),
        SAMPLE_RATE,
        audio.astype(np.int16)
    )

    print(
        "\n[PARALLEL] Starting transcription "
        "and speaker identification..."
    )

    # --------------------------------------------------------
    # 3. Run transcription and diarization in parallel.
    # --------------------------------------------------------

    transcription_future = turn_executor.submit(
        timed_call,
        "TRANSCRIPTION",
        transcribe_audio,
        str(LATEST_TURN_FILE)
    )

    diarization_future = turn_executor.submit(
        timed_call,
        "DIARIZATION",
        diarize_session,
        worker
    )

    try:
        transcription = transcription_future.result()

    except Exception as error:

        print("[TRANSCRIPTION ERROR]", error)
        emit(on_event, ERROR, source="transcription",
             message=str(error), fatal=False)
        transcription = None

    print("\nTRANSCRIPTION:", transcription)

    try:
        result = diarization_future.result()

    except Exception as error:

        print("[DIARIZATION ERROR]", error)
        emit(on_event, ERROR, source="diarization",
             message=str(error), fatal=False)
        result = None

    if not transcription:

        print("[TRANSCRIPTION] No speech detected.")

        return session_audio, identity_state

    # A transcript is kept even when the speaker cannot be determined.
    latest_speaker = None
    role = "UNKNOWN"

    if result is not None:

        try:
            latest_speaker, role, identity_state = identify_turn(
                result,
                turn_start,
                turn_end,
                identity_state,
                select_speaker,
                stop_event,
                on_event
            )

        except Exception as error:

            print("[IDENTITY ERROR]", error)
            emit(on_event, ERROR, source="identification",
                 message=str(error), fatal=False)

    print("Conversation role:", role)

    # --------------------------------------------------------
    # 8. Update conversation history.
    # --------------------------------------------------------

    history.append({
        "role": role,
        "speaker": latest_speaker,
        "text": transcription
    })

    if len(history) > MAX_HISTORY_MESSAGES:

        del history[:-MAX_HISTORY_MESSAGES]

    emit(on_event, TURN, turn_id=turn_id, role=role,
         speaker=latest_speaker, text=transcription,
         experimental=SPEAKER_ID_EXPERIMENTAL)

    # --------------------------------------------------------
    # 9. Generate contextual suggestion asynchronously.
    # --------------------------------------------------------

    if role == "OTHER" and is_meaningful(transcription):

        conversation = build_conversation(history)

        queue_suggestion(suggestion_queue, conversation, turn_id)

        print(
            "[INTELLIGENCE] Suggestion request queued. "
            "Listening pipeline continues."
        )

    print(
        f"\n[TIMING] TOTAL TURN PROCESSING: "
        f"{time.perf_counter() - turn_processing_start:.2f} seconds"
    )

    return session_audio, identity_state


# ============================================================
# MAIN APPLICATION
# ============================================================

def calibrate_threshold(stop_event):

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=BLOCK_SIZE
    ) as stream:

        noise_levels = []

        for _ in range(16):

            if stop_event.is_set():
                return None

            frame, overflowed = stream.read(BLOCK_SIZE)

            volume = np.sqrt(
                np.mean(frame.astype(np.float32) ** 2)
            )

            noise_levels.append(volume)

    noise_level = np.mean(noise_levels)

    threshold = max(
        400,
        noise_level * 2.5
    )

    print(
        "Background noise:",
        round(noise_level, 2)
    )

    print(
        "Speech threshold:",
        round(threshold, 2)
    )

    return threshold


def stop_worker(worker):

    try:
        worker.terminate()
        worker.wait(timeout=5)

    except subprocess.TimeoutExpired:
        worker.kill()
        worker.wait(timeout=5)

    except Exception as error:
        print("Could not stop diarization worker:", error)


# Sessions share the audio files, so only one may run per process.
_session_lock = threading.Lock()

# Latest capture thread. If it outlives its session (for example, stuck in a
# microphone read), no new session may start until it has exited.
_capture_thread = None


def listen_continuously(
    stop_event=None,
    on_event=None,
    select_speaker=None
):
    """Run one listening session until stopped.

    stop_event: threading.Event; set it from any thread to stop. Use a new
        one for each session. The turn being processed finishes first.
    on_event: callable(dict); see audio.engine_events.
    select_speaker: callable(speakers, stop_event) -> label or None.
        Defaults to the command-line prompt. It runs on the processing
        thread, and should return None once stop_event is set.

    Raises RuntimeError if a session is already running in this process, or
    if an earlier session's capture thread has not exited yet.
    "stopped" is the last event of a session, and is delivered before another
    session can start.
    """

    if not _session_lock.acquire(blocking=False):
        raise RuntimeError("A NARADA session is already running.")

    try:
        if _capture_thread is not None and _capture_thread.is_alive():
            raise RuntimeError(
                "The previous session's microphone capture is still running."
            )

        events = SessionEvents(on_event)

        try:
            _run_session(stop_event, events, select_speaker)

        finally:
            emit(events, SESSION_STATE, state="stopped")

    finally:
        _session_lock.release()


def _run_session(stop_event, on_event, select_speaker):

    global _capture_thread

    if stop_event is None:
        stop_event = threading.Event()

    print("\n========== NARADA LIVE CONVERSATION ==========")

    worker = None
    threads = []
    turn_count = 0

    try:

        emit(on_event, SESSION_STATE, state="starting")

        if stop_event.is_set():
            return

        print("\nInitialising speech recognition...")
        print("Initialising speaker recognition...")

        worker = start_diarization_worker()

        if stop_event.is_set():
            return

        print("\nCalibrating microphone. Stay quiet.")
        emit(on_event, SESSION_STATE, state="calibrating")

        threshold = calibrate_threshold(stop_event)

        if threshold is None:
            return

        audio_queue = queue.Queue()
        suggestion_queue = queue.Queue(maxsize=1)

        threads = [
            threading.Thread(
                target=capture_audio,
                args=(audio_queue, stop_event, threshold, on_event),
                daemon=True
            ),
            threading.Thread(
                target=suggestion_worker,
                args=(suggestion_queue, stop_event, on_event),
                daemon=True
            )
        ]

        _capture_thread = threads[0]

        for thread in threads:
            thread.start()

        session_audio = np.array([], dtype=np.int16)

        history = []

        identity_state = {
            "user_profile": None,
            "other_profile": None,
            "user_samples": 0,
            "other_samples": 0
        }

        while not stop_event.is_set():

            try:

                audio = audio_queue.get(timeout=0.25)

            except queue.Empty:
                continue

            turn_count += 1

            print("\n--------------------------------------------")
            print("NEW TURN:", turn_count)
            print("--------------------------------------------")

            try:

                session_audio, identity_state = process_conversation_turn(
                    audio,
                    worker,
                    session_audio,
                    history,
                    identity_state,
                    suggestion_queue,
                    select_speaker=select_speaker,
                    stop_event=stop_event,
                    on_event=on_event,
                    turn_id=turn_count
                )

            except Exception as error:

                print(
                    "\n[PROCESSING ERROR]",
                    error
                )

                print(
                    "Continuing with the next audio turn."
                )

                emit(on_event, ERROR, source="processing",
                     message=str(error), fatal=False)

    except KeyboardInterrupt:

        print("\nStopping NARADA...")

    except Exception as error:

        emit(on_event, ERROR, source="session",
             message=str(error), fatal=True)

        raise

    finally:

        stop_event.set()

        emit(on_event, SESSION_STATE, state="stopping")

        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=2)

        if threads and threads[0].is_alive():
            message = (
                "Microphone capture did not stop. New sessions are blocked "
                "until it exits."
            )
            print(message)
            emit(on_event, ERROR, source="microphone",
                 message=message, fatal=True)

        if worker is not None:
            stop_worker(worker)

        print("\nNARADA session ended.")

        print(
            "Total processed turns:",
            turn_count
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    listen_continuously()

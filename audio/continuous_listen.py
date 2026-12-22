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
# SHARED QUEUES
# ============================================================

audio_queue = queue.Queue()

suggestion_queue = queue.Queue(maxsize=1)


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


def capture_audio(audio_queue, stop_event, threshold):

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


def enroll_speaker_profiles(result, identity_state):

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

    user_speaker = map_user_speaker(speakers)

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

def map_user_speaker(speakers):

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

def queue_suggestion(conversation):

    request = {
        "conversation": conversation,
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


def suggestion_worker(stop_event):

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

            if not suggestion:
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

        except Exception as error:

            print(
                "\nSuggestion worker error:",
                error
            )

        finally:

            suggestion_queue.task_done()


# ============================================================
# CONVERSATION PROCESSING
# ============================================================


def process_conversation_turn(
    audio,
    worker,
    session_audio,
    history,
    identity_state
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
        transcription = None

    print("\nTRANSCRIPTION:", transcription)

    try:
        result = diarization_future.result()

    except Exception as error:

        print("[DIARIZATION ERROR]", error)

        return session_audio, identity_state

    if not transcription:

        print("[TRANSCRIPTION] No speech detected.")

        return session_audio, identity_state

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

        return session_audio, identity_state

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
            identity_state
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

    # --------------------------------------------------------
    # 9. Generate contextual suggestion asynchronously.
    # --------------------------------------------------------

    if role == "OTHER" and is_meaningful(transcription):

        conversation = build_conversation(history)

        queue_suggestion(conversation)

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

def listen_continuously():

    print("\n========== NARADA LIVE CONVERSATION ==========")

    print("\nInitialising speech recognition...")
    print("Initialising speaker recognition...")

    worker = start_diarization_worker()

    print("\nCalibrating microphone. Stay quiet.")

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=BLOCK_SIZE
    ) as stream:

        noise_levels = []

        for _ in range(16):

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

    stop_event = threading.Event()

    capture_thread = threading.Thread(

        target=capture_audio,

        args=(
            audio_queue,
            stop_event,
            threshold
        ),

        daemon=True
    )

    intelligence_thread = threading.Thread(

        target=suggestion_worker,

        args=(stop_event,),

        daemon=True
    )

    capture_thread.start()
    intelligence_thread.start()

    session_audio = np.array([], dtype=np.int16)

    history = []

    identity_state = {
    "user_profile": None,
    "other_profile": None,
    "user_samples": 0,
    "other_samples": 0
    }

    turn_count = 0

    try:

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

                session_audio, identity_state = process_conversation_turn(audio,worker,session_audio,history,identity_state)

            except Exception as error:

                print(
                    "\n[PROCESSING ERROR]",
                    error
                )

                print(
                    "Continuing with the next audio turn."
                )

    except KeyboardInterrupt:

        print("\nStopping NARADA...")

    finally:

        stop_event.set()

        try:

            worker.terminate()
            worker.wait(timeout=5)

        except Exception:
            pass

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

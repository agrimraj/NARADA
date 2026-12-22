
import json
import subprocess
import tempfile
import time

from pathlib import Path

import numpy as np
import soundfile as sf


PROJECT_DIR = Path(__file__).resolve().parents[2]

SESSION_FILE = (
    PROJECT_DIR
    / "audio"
    / "live_sessions"
    / "current_session.wav"
)

WORKER_FILE = (
    PROJECT_DIR
    / "experiments"
    / "diarization"
    / "live_worker.py"
)

PYTHON = (
    PROJECT_DIR
    / ".venv-diarization"
    / "Scripts"
    / "python.exe"
)

WINDOW_SECONDS = 10
STEP_SECONDS = 5

audio, sample_rate = sf.read(
    SESSION_FILE,
    dtype="float32",
    always_2d=True
)

total_duration = len(audio) / sample_rate

worker = subprocess.Popen(
    [str(PYTHON), str(WORKER_FILE)],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=None,
    text=True,
    bufsize=1
)

ready = worker.stdout.readline().strip()

if ready != "NARADA_DIARIZATION_READY":
    worker.kill()
    raise RuntimeError("Worker failed to initialise.")

window_samples = WINDOW_SECONDS * sample_rate
step_samples = STEP_SECONDS * sample_rate

print("\n========== NARADA ACTIVITY DIAGNOSTIC ==========")

try:

    for start in range(
        0,
        len(audio) - window_samples + 1,
        step_samples
    ):

        end = start + window_samples
        window = audio[start:end]

        start_seconds = start / sample_rate

        # Approximate audio activity, not speech recognition.
        mono = np.mean(window, axis=1)

        frame_size = int(0.020 * sample_rate)

        usable = len(mono) // frame_size * frame_size

        frames = mono[:usable].reshape(
            -1,
            frame_size
        )

        rms = np.sqrt(np.mean(frames ** 2, axis=1))

        active_frames = np.sum(rms > 0.01)

        activity_percent = (
            active_frames / len(rms) * 100
        )

        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as temp:

            temp_path = Path(temp.name)

        try:

            sf.write(temp_path, window, sample_rate)

            request = {"audio_path": str(temp_path)}

            tick = time.perf_counter()

            worker.stdin.write(json.dumps(request) + "\n")
            worker.stdin.flush()

            result = json.loads(worker.stdout.readline())

            elapsed = time.perf_counter() - tick

            if "error" in result:
                print("ERROR:", result["error"])
                continue

            print(
                f"\nWindow {start_seconds:.1f}s - "
                f"{start_seconds + WINDOW_SECONDS:.1f}s"
            )

            print(f"Processing: {elapsed:.2f}s")
            print(f"Approx. active audio: {activity_percent:.1f}%")
            print(f"Speakers: {result['speakers']}")

            for segment in result["segments"]:

                global_start = (
                    start_seconds + segment["start"]
                )

                global_end = (
                    start_seconds + segment["end"]
                )

                print(
                    f"{global_start:.2f}s - "
                    f"{global_end:.2f}s : "
                    f"{segment['speaker']}"
                )

        finally:

            temp_path.unlink(missing_ok=True)

finally:

    worker.terminate()
    worker.wait()

print("\nDiagnostic complete.")

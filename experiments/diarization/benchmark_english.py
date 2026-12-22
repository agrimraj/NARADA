
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from pyannote.audio import Pipeline


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

AUDIO_PATH = (
    PROJECT_DIR
    / "audio"
    / "live_sessions"
    / "current_session.wav"
)
MODEL_NAME = "pyannote/speaker-diarization-community-1"

START_TIME = 0
END_TIME = 68

WINDOW_SIZE = 10
STEP_SIZE = 5


# --------------------------------------------------
# LOAD AUDIO
# --------------------------------------------------

print("\n========== NARADA ENGLISH DIAGNOSTIC ==========\n")

if not AUDIO_PATH.exists():
    raise FileNotFoundError(
        f"Audio file not found: {AUDIO_PATH}"
    )

audio, sample_rate = sf.read(
    AUDIO_PATH,
    dtype="float32",
    always_2d=True
)

audio = audio.T

duration = audio.shape[1] / sample_rate

print(f"Audio duration: {duration:.2f}s")
print(f"Sample rate: {sample_rate}")
print(f"Channels: {audio.shape[0]}")

if duration < END_TIME:
    raise ValueError(
        f"Recording is only {duration:.2f}s long."
    )


# --------------------------------------------------
# LOAD PYANNOTE
# --------------------------------------------------

print("\nLoading Pyannote...")

pipeline = Pipeline.from_pretrained(MODEL_NAME)

if pipeline is None:
    raise RuntimeError("Could not load Pyannote model.")

pipeline.to(torch.device("cpu"))

print("Pyannote ready.")


# --------------------------------------------------
# PROCESS WINDOWS
# --------------------------------------------------

results = []

window_start = START_TIME

while window_start + WINDOW_SIZE <= END_TIME:

    window_end = window_start + WINDOW_SIZE

    start_sample = int(window_start * sample_rate)
    end_sample = int(window_end * sample_rate)

    window_audio = audio[:, start_sample:end_sample]

    waveform = torch.from_numpy(
        np.ascontiguousarray(window_audio)
    )

    print(
        f"\nProcessing {window_start:02d}-{window_end:02d}s..."
    )

    start_clock = time.perf_counter()

    output = pipeline({
        "waveform": waveform,
        "sample_rate": sample_rate
    })

    elapsed = time.perf_counter() - start_clock

    segments = []

    for segment, _, speaker in (
        output.speaker_diarization.itertracks(
            yield_label=True
        )
    ):

        global_start = window_start + segment.start
        global_end = window_start + segment.end

        segments.append({
            "start": global_start,
            "end": global_end,
            "speaker": str(speaker)
        })

    speakers = sorted({
        segment["speaker"]
        for segment in segments
    })

    results.append({
        "window_start": window_start,
        "window_end": window_end,
        "speakers": speakers,
        "segments": segments,
        "elapsed": elapsed
    })

    print(f"Processing time: {elapsed:.2f}s")
    print(f"Detected speakers: {speakers}")

    for segment in segments:

        print(
            f"  {segment['start']:06.2f}s - "
            f"{segment['end']:06.2f}s : "
            f"{segment['speaker']}"
        )

    window_start += STEP_SIZE


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n========== SUMMARY ==========\n")

for result in results:

    print(
        f"{result['window_start']:02d}-"
        f"{result['window_end']:02d}s | "
        f"{len(result['speakers'])} speakers | "
        f"{result['elapsed']:.2f}s"
    )

average_time = np.mean([
    result["elapsed"]
    for result in results
])

print(f"\nAverage processing time: {average_time:.2f}s")

print("\n========== DIAGNOSTIC COMPLETE ==========\n")

import numpy as np
import sounddevice as sd
import soundfile as sf
import torch

from pathlib import Path
from pyannote.audio import Pipeline

SAMPLE_RATE = 16000
DURATION = 5

BASE_DIR = Path(__file__).resolve().parent
RECORDING_FILE = BASE_DIR / "user_calibration.wav"
EMBEDDING_FILE = BASE_DIR / "user_voice_reference.npy"

print("NARADA Voice Calibration")
print("------------------------")

print("\nLoading NARADA diarization pipeline...")

pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-community-1"
)

pipeline.to(torch.device("cpu"))

# Reuse the embedding model already inside the pipeline.
embedding_model = pipeline._inferences["_embedding"]

SAMPLE_RATE = embedding_model.sample_rate

print("Embedding model ready!")
print("Sample rate:", SAMPLE_RATE)

print("\nSpeak naturally for 5 seconds.")
print("Use your normal conversational voice.")
print("Recording starts in 3 seconds...")

sd.sleep(3000)

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32"
)

sd.wait()

audio = audio.flatten()

sf.write(
    str(RECORDING_FILE),
    audio,
    SAMPLE_RATE
)

print("\nCalibration recording saved!")

# Required shape: (batch, channels, samples)
waveform = torch.from_numpy(audio).reshape(1, 1, -1)

print("Generating voice reference...")

embedding = embedding_model(waveform)

embedding = np.asarray(embedding).reshape(-1)

if not np.all(np.isfinite(embedding)):
    raise ValueError("Invalid voice embedding!")

if np.linalg.norm(embedding) == 0:
    raise ValueError("Empty voice embedding!")

np.save(EMBEDDING_FILE, embedding)

print("\n========== CALIBRATION COMPLETE ==========")
print("Embedding dimensions:", embedding.shape)
print("Voice reference:", EMBEDDING_FILE)
print("NARADA has saved your voice reference.")

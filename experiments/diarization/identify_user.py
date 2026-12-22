import json
import numpy as np
import soundfile as sf
import torch

from pathlib import Path
from pyannote.audio import Pipeline

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parents[1]

AUDIO_FILE = PROJECT_DIR / "narada_conversation_test.wav"
SEGMENTS_FILE = BASE_DIR / "speaker_segments.json"
REFERENCE_FILE = BASE_DIR / "user_voice_reference.npy"

MIN_DURATION = 1.0
CHUNK_DURATION = 2.0


def cosine_similarity(a, b):
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(np.dot(a, b))


print("\n========== NARADA SPEAKER IDENTIFICATION ==========")

# Check files
for file in [AUDIO_FILE, SEGMENTS_FILE, REFERENCE_FILE]:
    if not file.exists():
        raise FileNotFoundError(f"Missing file: {file}")

# Load saved voice reference
user_reference = np.load(REFERENCE_FILE)

# Load conversation audio
audio, sample_rate = sf.read(
    str(AUDIO_FILE),
    dtype="float32"
)

if audio.ndim == 2:
    audio = audio.mean(axis=1)

# Load diarization results
with open(SEGMENTS_FILE, "r") as file:
    speaker_segments = json.load(file)

print("Conversation loaded.")
print("Sample rate:", sample_rate)

# Reuse the existing diarization model's embedding component
print("\nLoading speaker embedding model...")

pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-community-1"
)

pipeline.to(torch.device("cpu"))

embedding_model = pipeline._inferences["_embedding"]
target_rate = embedding_model.sample_rate

if sample_rate != target_rate:
    raise ValueError(
        f"Audio sample rate is {sample_rate}, "
        f"but embedding model requires {target_rate}."
    )

print("Embedding model ready.")

# Collect speech chunks for each speaker
speaker_chunks = {}

for segment in speaker_segments:
    speaker = segment["speaker"]

    start = max(0, int(segment["start"] * sample_rate))
    end = min(len(audio), int(segment["end"] * sample_rate))

    speech = audio[start:end]

    if len(speech) < int(MIN_DURATION * sample_rate):
        continue

    chunk_size = int(CHUNK_DURATION * sample_rate)

    for offset in range(0, len(speech), chunk_size):
        chunk = speech[offset:offset + chunk_size]

        if len(chunk) < int(MIN_DURATION * sample_rate):
            continue

        # Pad shorter chunks to a consistent duration.
        if len(chunk) < chunk_size:
            chunk = np.pad(
                chunk,
                (0, chunk_size - len(chunk))
            )

        speaker_chunks.setdefault(speaker, []).append(chunk)

# Generate an average embedding for each speaker
speaker_embeddings = {}

print("\nExtracting speaker embeddings...")

for speaker, chunks in speaker_chunks.items():

    waveform = torch.tensor(
        np.asarray(chunks),
        dtype=torch.float32
    ).unsqueeze(1)

    embeddings = embedding_model(waveform)

    embeddings = np.asarray(embeddings)

    # Normalize individual embeddings before averaging.
    norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True
    ) + 1e-10

    embeddings = embeddings / norms

    average_embedding = np.mean(embeddings, axis=0)

    average_embedding /= (
        np.linalg.norm(average_embedding) + 1e-10
    )

    speaker_embeddings[speaker] = average_embedding

    print(
        f"{speaker}: {len(chunks)} speech chunks processed."
    )

if len(speaker_embeddings) < 2:
    raise RuntimeError(
        "Could not obtain embeddings for at least two speakers."
    )

# Compare against calibrated voice
print("\n========== VOICE SIMILARITY ==========")

similarities = {}

for speaker, embedding in speaker_embeddings.items():
    similarity = cosine_similarity(
        user_reference,
        embedding
    )

    similarities[speaker] = similarity

    print(f"{speaker}: {similarity:.4f}")

# Rank candidates
ranked = sorted(
    similarities.items(),
    key=lambda item: item[1],
    reverse=True
)

best_speaker, best_score = ranked[0]
second_speaker, second_score = ranked[1]

margin = best_score - second_score

print("\n========== IDENTIFICATION RESULT ==========")
print("Most similar speaker:", best_speaker)
print("Similarity margin:", round(margin, 4))

if margin >= 0.05:
    print("PROVISIONAL USER MATCH:", best_speaker)
else:
    print("IDENTITY UNCERTAIN")
    print("More calibration or conversation audio is needed.")
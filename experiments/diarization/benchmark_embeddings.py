import torch
import numpy as np
import soundfile as sf

from pathlib import Path
from pyannote.audio import Pipeline
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_DIR = Path(__file__).resolve().parents[2]

AUDIO_PATH = (
    PROJECT_DIR
    / "audio"
    / "live_sessions"
    / "current_session.wav"
)

SAMPLE_RATE = 16000
WINDOW_SIZE = 10
STEP_SIZE = 5

ENGLISH_END = 68


def main():

    print("Loading audio...")

    audio, sample_rate = sf.read(
        str(AUDIO_PATH),
        dtype="float32"
    )

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    assert sample_rate == SAMPLE_RATE

    print("Loading Pyannote...")

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1"
    )


    pipeline.to(torch.device("cpu"))

    print("\nRunning embedding benchmark...\n")

    windows = []

    for start in range(
        0,
        ENGLISH_END - WINDOW_SIZE + 1,
        STEP_SIZE
    ):

        end = start + WINDOW_SIZE

        chunk = audio[
            int(start * sample_rate):
            int(end * sample_rate)
        ]
        file_data = {
            "waveform": torch.from_numpy(chunk).float().unsqueeze(0),
            "sample_rate": sample_rate,
            "uri": f"window_{start}"
        }
        result = pipeline(file_data)

        embeddings = result.speaker_embeddings

        labels = result.speaker_diarization.labels()
        print(
            f"{start:02d}-{end:02d}s | "
            f"Speakers: {len(labels)} | "
            f"Embeddings: {embeddings.shape}"
        )
        for index, label in enumerate(labels):
            windows.append({
        "start": start,
        "end": end,
        "speaker": label,
        "embedding": embeddings[index]
    })

    print("\n========== SIMILARITY MATRIX ==========\n")

    vectors = np.array([
        item["embedding"]
        for item in windows
    ])
    # --------------------------------------------------------
    #  BUILD CONFIRMED USER VOICE PROFILE
    user_anchor_keys = {
        (10, 20, "SPEAKER_01"),
        (35, 45, "SPEAKER_01"),
        (40, 50, "SPEAKER_01"),
        }
    user_samples = [
        item["embedding"]
        for item in windows
        if (
            item["start"],
            item["end"],
            item["speaker"]
        ) in user_anchor_keys
    ]
    if len(user_samples) != 3:
        raise RuntimeError(
        f"Expected 3 USER anchors, found {len(user_samples)}"
    )
    # Normalize each embedding.
    normalized_samples = []
    for embedding in user_samples:
        normalized_samples.append(
        embedding / (np.linalg.norm(embedding) + 1e-10)
    )
    # Average the confirmed samples.
    user_profile = np.mean(
        normalized_samples,
        axis=0
    )
    # Normalize the resulting profile.
    user_profile /= (
        np.linalg.norm(user_profile) + 1e-10
    )
    # --------------------------------------------------------
    # BUILD OTHER VOICE PROFILE
    # --------------------------------------------------------
    other_anchor_key = (20, 30, "SPEAKER_00")
    other_samples = [
        item["embedding"]
        for item in windows
        if (
            item["start"],
            item["end"],
            item["speaker"]
        ) == other_anchor_key
    ]
    if len(other_samples) != 1:
        raise RuntimeError(
            f"Expected 1 OTHER anchor, found {len(other_samples)}"
        )
    other_profile = other_samples[0].copy()
    other_profile /= (
        np.linalg.norm(other_profile) + 1e-10
    )
    # --------------------------------------------------------
    # VALIDATE BOTH PROFILES
    # --------------------------------------------------------
    print("\n========== DUAL PROFILE VALIDATION ==========")
    for item in windows:
        embedding = item["embedding"]
        embedding = embedding / (
            np.linalg.norm(embedding) + 1e-10
        )
        user_similarity = float(
            np.dot(embedding, user_profile)
        )
        other_similarity = float(
            np.dot(embedding, other_profile)
        )
        difference = user_similarity - other_similarity
        print(
            f"{item['start']:02d}-{item['end']:02d}s "
            f"{item['speaker']:<12} "
            f"USER: {user_similarity:.4f} | "
            f"OTHER: {other_similarity:.4f} | "
            f"DIFF: {difference:+.4f}"
        )

    # --------------------------------------------------------
    # EXPERIMENTAL IDENTITY CLASSIFIER
    # --------------------------------------------------------
    USER_THRESHOLD = 0.70
    OTHER_THRESHOLD = 0.70
    MIN_MARGIN = 0.15
    print("\n========== CLASSIFIER TEST ==========")
    for item in windows:
        embedding = item["embedding"]
        embedding = embedding / (
            np.linalg.norm(embedding) + 1e-10
        )
        user_score = float(
            np.dot(embedding, user_profile)
        )
        other_score = float(
            np.dot(embedding, other_profile)
        )
        margin = abs(user_score - other_score)
        if (
            user_score >= USER_THRESHOLD
            and user_score > other_score
            and margin >= MIN_MARGIN
        ):
            predicted = "USER"

        elif (
            other_score >= OTHER_THRESHOLD
            and other_score > user_score
            and margin >= MIN_MARGIN
        ):
            predicted = "OTHER"
        else:
            predicted = "UNKNOWN"

        print(
            f"{item['start']:02d}-{item['end']:02d}s "
            f"{item['speaker']:<12} "
            f"Predicted: {predicted:<8} "
            f"(U={user_score:.3f}, O={other_score:.3f})"
        )




    similarities = cosine_similarity(vectors)

    for i, item in enumerate(windows):

        print(
            f"Window {item['start']:02d}-{item['end']:02d}s "
            f"{item['speaker']}:"
        )

        for j, other in enumerate(windows):

            if i >= j:
                continue

            similarity = similarities[i, j]

            print(
                f"  vs {other['start']:02d}-{other['end']:02d}s "
                f"{other['speaker']} = {similarity:.4f}"
            )

        print()

    print("Benchmark completed.")


if __name__ == "__main__":
    main()

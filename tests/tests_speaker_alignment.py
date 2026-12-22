import json

from speech.speech_to_text import transcribe_audio_with_timestamps
from intelligence.speaker_alignment import align_transcription_with_speakers


AUDIO_FILE = "narada_conversation_test.wav"

SPEAKER_FILE = (
    "experiments/diarization/speaker_segments.json"
)


print("Loading speaker timestamps...")

with open(SPEAKER_FILE, "r", encoding="utf-8") as file:
    speaker_segments = json.load(file)


print("Speaker timestamps loaded!")
print("\nTranscribing conversation...")

transcription = transcribe_audio_with_timestamps(
    AUDIO_FILE
)

if not transcription:
    raise RuntimeError("Transcription failed!")


print("\nAligning words with speakers...")

aligned_transcript = align_transcription_with_speakers(
    transcription,
    speaker_segments
)


print("\n========== NARADA ALIGNED CONVERSATION ==========\n")

for segment in aligned_transcript:

    print(
        f"\n[{segment['speaker']}] {segment['text']}"
    )

    print(
        f"Sentence coverage: {segment['confidence']:.2f}"
    )

    for word in segment["words"]:

        print(
            f"    {word['start']:.2f}s - "
            f"{word['end']:.2f}s | "
            f"{word['speaker']} | "
            f"{word['confidence']:.2f} | "
            f"{word['text']}"
        )
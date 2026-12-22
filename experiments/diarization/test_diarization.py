import json
from pathlib import Path

import torch
import soundfile as sf
from pyannote.audio import Pipeline


print("Loading NARADA speaker diarization model...")

pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-community-1"
)

pipeline.to(torch.device("cpu"))

print("Diarization model loaded successfully!")

audio_file = input(
    "Enter audio file path: "
).strip().strip('"')

print("\nReading audio directly with SoundFile...")

audio, sample_rate = sf.read(
    audio_file,
    dtype="float32",
    always_2d=True
)

waveform = torch.from_numpy(audio.T.copy())

print(f"Sample rate: {sample_rate} Hz")
print(f"Channels: {waveform.shape[0]}")
print(f"Duration: {waveform.shape[1] / sample_rate:.2f} seconds")

audio_input = {
    "waveform": waveform,
    "sample_rate": sample_rate
}

print("\nProcessing conversation...")

output = pipeline(audio_input)
print("\n========== DIARIZATION METADATA ==========\n")

print("Detected speakers:", output.speaker_diarization.labels())

print("\nSpeaker turn count:")

print(
    len(list(
        output.speaker_diarization.itertracks(
            yield_label=True
        )
    ))
)

print("\n========== DIARIZATION RESULTS ==========\n")

speaker_segments = []

for segment, track, speaker in output.speaker_diarization.itertracks(
    yield_label=True
):

    start = float(segment.start)
    end = float(segment.end)

    speaker_segments.append({
        "start": start,
        "end": end,
        "speaker": speaker
    })

    print(
        f"{start:.2f}s - {end:.2f}s : {speaker}"
    )

speakers = set(
    item["speaker"] for item in speaker_segments
)

print(f"\nNumber of speakers detected: {len(speakers)}")

# Save diarization results
output_file = (
    Path(__file__).resolve().parent
    / "speaker_segments.json"
)

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(
        speaker_segments,
        file,
        indent=4
    )

print(f"\nSpeaker data saved to: {output_file}")
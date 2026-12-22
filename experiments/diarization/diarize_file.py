import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
from pyannote.audio import Pipeline


def diarize(audio_path, output_path):

    audio_path = Path(audio_path)
    output_path = Path(output_path)

    print("Loading NARADA diarization model...")

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1"
    )

    pipeline.to(torch.device("cpu"))

    print("Reading conversation...")

    audio, sample_rate = sf.read(
        str(audio_path),
        dtype="float32",
        always_2d=True
    )

    waveform = torch.from_numpy(audio.T.copy())

    audio_input = {
        "waveform": waveform,
        "sample_rate": sample_rate
    }

    print("Identifying speaker turns...")

    output = pipeline(audio_input)

    segments = []

    for segment, track, speaker in (
        output.speaker_diarization.itertracks(yield_label=True)
    ):
        segments.append({
            "start": float(segment.start),
            "end": float(segment.end),
            "speaker": speaker
        })

    segments.sort(key=lambda item: item["start"])

    result = {
        "audio_file": str(audio_path),
        "sample_rate": sample_rate,
        "duration": len(audio) / sample_rate,
        "speakers": sorted(set(
            item["speaker"] for item in segments
        )),
        "segments": segments
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    print("\n========== DIARIZATION COMPLETE ==========")
    print("Duration:", round(result["duration"], 2), "seconds")
    print("Speakers:", result["speakers"])
    print("Speaker turns:", len(segments))
    print("Saved:", output_path)

    for segment in segments:
        print(
            f"{segment['start']:.2f}s - "
            f"{segment['end']:.2f}s : "
            f"{segment['speaker']}"
        )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--audio", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    diarize(args.audio, args.output)
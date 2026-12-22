import json
import time
from pathlib import Path

import scipy.io.wavfile as wav

from speech.speech_to_text import transcribe_audio
from intelligence.llm import generate_question


PROJECT_DIR = Path(__file__).resolve().parent.parent

AUDIO_FILE = PROJECT_DIR / "narada_conversation_test.wav"

SEGMENTS_FILE = (
    PROJECT_DIR
    / "experiments"
    / "diarization"
    / "speaker_segments.json"
)

TEMP_DIR = PROJECT_DIR / "audio" / "temp_turns"

MIN_TURN_DURATION = 0.8
MAX_SUGGESTIONS = 3


def load_data():

    with open(SEGMENTS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    sample_rate, audio = wav.read(str(AUDIO_FILE))

    return data, sample_rate, audio


def extract_turn(audio, sample_rate, start, end, index):

    start_sample = int(start * sample_rate)
    end_sample = int(end * sample_rate)

    segment_audio = audio[start_sample:end_sample]

    if len(segment_audio) == 0:
        return None

    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    filename = TEMP_DIR / f"turn_{index}.wav"

    wav.write(
        str(filename),
        sample_rate,
        segment_audio
    )

    return filename


def transcribe_turns(data, sample_rate, audio):

    conversation = []

    segments = sorted(
        data["segments"],
        key=lambda item: item["start"]
    )

    print("\nTranscribing speaker turns...")

    for index, segment in enumerate(segments, start=1):

        duration = segment["end"] - segment["start"]

        if duration < MIN_TURN_DURATION:
            continue

        filename = extract_turn(
            audio,
            sample_rate,
            segment["start"],
            segment["end"],
            index
        )

        if filename is None:
            continue

        print(
            f"\nTurn {index}: "
            f"{segment['speaker']} "
            f"({duration:.2f}s)"
        )

        text = transcribe_audio(str(filename))

        if not text:
            print("No usable transcription.")
            continue

        message = {
            "speaker": segment["speaker"],
            "text": text.strip(),
            "start": segment["start"],
            "end": segment["end"]
        }

        conversation.append(message)

        print("Transcription:", text)

    return conversation


def map_speakers(conversation):

    speakers = sorted(set(
        message["speaker"] for message in conversation
    ))

    print("\n========== SPEAKER MAPPING ==========")

    for speaker in speakers:
        print(speaker)

    if len(speakers) < 2:
        print("WARNING: Fewer than two speakers detected.")

    user_input = input(
        "\nWhich speaker represents YOU? Enter label or number: "
    ).strip().upper()

    if user_input.isdigit():
        user_input = f"SPEAKER_{int(user_input):02d}"

    if user_input not in speakers:
        print("Invalid speaker selection:", user_input)
        return None

    print("Your speaker:", user_input)

    return user_input

def generate_suggestions(conversation, user_speaker):

    history = []
    suggestion_count = 0

    print("\n========== NARADA CONVERSATION ANALYSIS ==========")

    for message in conversation:

        role = (
            "USER"
            if message["speaker"] == user_speaker
            else "OTHER"
        )

        history.append(
            f"{role}: {message['text']}"
        )

        if role != "OTHER":
            continue

        if suggestion_count >= MAX_SUGGESTIONS:
            continue

        conversation_text = "\n".join(history)

        print("\nAnalysing conversation...")

        suggestion = generate_question(
            conversation_text,
            user_speaker="USER"
        )

        if not suggestion:
            continue

        if suggestion.strip() == "INSUFFICIENT_CONTEXT":
            continue

        suggestion_count += 1

        print(
            f"\nNARADA SUGGESTION {suggestion_count}:"
        )

        print(suggestion)

    print("\n========== SESSION COMPLETE ==========")
    print("Conversation turns:", len(conversation))
    print("Suggestions generated:", suggestion_count)


def main():

    print("\n========== NARADA CONVERSATION ENGINE ==========")

    if not AUDIO_FILE.exists():
        print("Audio file not found:", AUDIO_FILE)
        return

    if not SEGMENTS_FILE.exists():
        print("Diarization results not found.")
        return

    data, sample_rate, audio = load_data()

    conversation = transcribe_turns(
        data,
        sample_rate,
        audio
    )

    if not conversation:
        print("No conversation could be transcribed.")
        return

    user_speaker = map_speakers(conversation)

    if user_speaker is None:
        return

    generate_suggestions(
        conversation,
        user_speaker
    )


if __name__ == "__main__":
    main()
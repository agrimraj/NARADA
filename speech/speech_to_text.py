from faster_whisper import WhisperModel

print("Loading NARADA speech recognition model...")

model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)

print("Speech recognition model loaded!")


def transcribe_audio_with_timestamps(audio_path):

    try:
        segments, info = model.transcribe(
            audio_path,
            beam_size=5,
            word_timestamps=True
        )

        transcription = []

        for segment in segments:

            words = []

            if segment.words:

                for word in segment.words:
                    words.append({
                        "start": word.start,
                        "end": word.end,
                        "text": word.word
                    })

            transcription.append({
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip(),
                "words": words
            })

        if not transcription:
            print("No clear speech detected.")
            return None

        return transcription

    except Exception as error:

        print(f"Speech recognition error: {error}")
        return None


def transcribe_audio(audio_path):

    segments = transcribe_audio_with_timestamps(audio_path)

    if not segments:
        return None

    transcription = " ".join(
        segment["text"] for segment in segments
    )

    return transcription.strip()
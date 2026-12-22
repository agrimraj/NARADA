from speech.speech_to_text import transcribe_audio_with_timestamps

audio_path = input("Enter WAV file path: ").strip().strip('"')

results = transcribe_audio_with_timestamps(audio_path)

if results:
    print("\n========== TIMESTAMPED TRANSCRIPTION ==========\n")

    for segment in results:
        print(
            f"{segment['start']:.2f}s - "
            f"{segment['end']:.2f}s | "
            f"{segment['text']}"
        )

        for word in segment["words"]:
            print(
                f"    {word['start']:.2f}s - "
                f"{word['end']:.2f}s | "
                f"{word['text']}"
            )
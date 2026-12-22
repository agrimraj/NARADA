from audio.continuous_listen import listen_and_record
from speech.speech_to_text import transcribe_audio


def main():

    print("\n========== NARADA ==========")
    print("Your conversational companion")

    # Step 1: Listen
    audio_file = listen_and_record()

    if audio_file is None:
        print("NARADA couldn't detect speech.")
        return

    # Step 2: Transcribe
    print("\nUnderstanding your speech...")

    text = transcribe_audio(audio_file)

    # Step 3: Display result
    print("\nYou said:")
    print(text)


if __name__ == "__main__":
    main()

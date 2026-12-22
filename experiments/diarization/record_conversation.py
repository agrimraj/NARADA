import sounddevice as sd
import soundfile as sf
import numpy as np

SAMPLE_RATE = 16000
DURATION = 60

print("NARADA Conversation Recorder")
print("-----------------------------")
print("Two people should participate.")
print("Recording starts in 3 seconds...")
sd.sleep(3000)

print("\nRECORDING... Start your conversation!")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32"
)

sd.wait()

filename = "narada_conversation_test.wav"

sf.write(filename, audio, SAMPLE_RATE)

print(f"\nRecording saved: {filename}")
print(f"Duration: {DURATION} seconds")
from faster_whisper import WhisperModel

print("Loading NARADA speech recognition model...")

model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)

print("Model loaded successfully!")

segments, info = model.transcribe(
    "test_recording.wav",
    beam_size=5
)

print("\nDetected language:", info.language)
print("Language probability:", info.language_probability)

print("\nTranscription:")

for segment in segments:
    print(segment.text)
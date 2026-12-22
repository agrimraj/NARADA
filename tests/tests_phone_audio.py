import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write

DURATION = 15
SAMPLE_RATE = 48000

print("Play Gemini Live through your phone speaker.")
print("Do not speak during this test.")
input("Press ENTER when Gemini is ready...")

device = sd.default.device[0]
print("Microphone device:", sd.query_devices(device))

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32",
    device=device
)

sd.wait()

rms = np.sqrt(np.mean(audio ** 2))
peak = np.max(np.abs(audio))

print("\nRMS:", rms)
print("Peak:", peak)

write(
    "tests/phone_audio.wav",
    SAMPLE_RATE,
    (np.clip(audio, -1, 1) * 32767).astype(np.int16)
)

print("Saved tests/phone_audio.wav")
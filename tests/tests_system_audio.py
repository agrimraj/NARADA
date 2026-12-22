import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write

DEVICE = 10
SAMPLE_RATE = 48000
DURATION = 10

print("NARADA SYSTEM AUDIO TEST")
print("Start Gemini Live and let it speak.")
print("Recording system audio for 10 seconds...")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=2,
    dtype="float32",
    device=DEVICE
)

sd.wait()

audio = np.asarray(audio)

rms = np.sqrt(np.mean(audio ** 2))
peak = np.max(np.abs(audio))

print("\n========== RESULTS ==========")
print("RMS:", rms)
print("Peak:", peak)

audio_int = np.int16(np.clip(audio, -1, 1) * 32767)

write(
    "tests/system_audio_test.wav",
    SAMPLE_RATE,
    audio_int
)

if rms > 0.001:
    print("SYSTEM AUDIO CAPTURE: SIGNAL DETECTED")
else:
    print("SYSTEM AUDIO CAPTURE: VERY QUIET OR SILENT")

print("Saved: tests/system_audio_test.wav")
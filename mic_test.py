import sounddevice as sd
import scipy.io.wavfile as wav

duration = 5
sample_rate = 16000

print("Recording starts in 3 seconds...")

sd.sleep(3000)

print("Recording... Speak now!")

audio = sd.rec(
    int(duration * sample_rate),
    samplerate=sample_rate,
    channels=1,
    dtype="int16"
)

sd.wait()

wav.write("test_recording.wav", sample_rate, audio)

print("Recording saved successfully!")
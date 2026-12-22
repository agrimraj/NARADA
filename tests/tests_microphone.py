import sounddevice as sd
import numpy as np
import time

SAMPLE_RATE = 16000
BLOCK_SIZE = 1024

print("Testing microphone input...")
print("Speak normally for 10 seconds.\n")

with sd.InputStream(
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="int16",
    blocksize=BLOCK_SIZE
) as stream:

    for i in range(100):

        frame, overflowed = stream.read(BLOCK_SIZE)

        volume = np.sqrt(
            np.mean(frame.astype(np.float32) ** 2)
        )

        print(f"Volume: {volume:.2f}")

        time.sleep(0.05)
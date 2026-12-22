
import sys
import json

import soundfile as sf
import torch
import numpy as np

from pyannote.audio import Pipeline


WINDOW_SECONDS = 10


def main():

    print(
        "Loading NARADA speaker recognition model...",
        file=sys.stderr,
        flush=True
    )

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1"
    )

    pipeline.to(torch.device("cpu"))

    print("NARADA_DIARIZATION_READY", flush=True)

    for line in sys.stdin:

        try:

            request = json.loads(line)

            audio_path = request["audio_path"]

            audio, sample_rate = sf.read(
                audio_path,
                dtype="float32",
                always_2d=True
            )

            # ------------------------------------------------
            # 1. Select the latest rolling audio window.
            # ------------------------------------------------

            duration = len(audio) / sample_rate

            window_end = min(
                float(request.get("window_end", duration)),
                duration
            )

            window_start = max(
                0,
                window_end - WINDOW_SECONDS
            )

            start_sample = int(
                window_start * sample_rate
            )

            end_sample = int(
                window_end * sample_rate
            )

            window_audio = audio[
                start_sample:end_sample
            ]

            if len(window_audio) == 0:

                raise ValueError(
                    "Selected audio window is empty."
                )

            waveform = torch.from_numpy(
                window_audio.T.copy()
            )

            # ------------------------------------------------
            # 2. Run diarization on this window only.
            # ------------------------------------------------

            output = pipeline({
                "waveform": waveform,
                "sample_rate": sample_rate
            })

            diarization = output.speaker_diarization

            labels = list(diarization.labels())

            # ------------------------------------------------
            # 3. Extract speaker embeddings.
            # ------------------------------------------------
            # ------------------------------------------------
            # 3. Inspect and extract speaker embeddings.
            # ------------------------------------------------

            embeddings = output.speaker_embeddings

            print(
                "\n[EMBEDDING INSPECTION]",
                file=sys.stderr,
                flush=True
            )
            print(
                "Output type:",
                type(embeddings),
                file=sys.stderr,
                flush=True
            )
            print(
                "Output value:",
                repr(embeddings)[:500],
                file=sys.stderr,
                flush=True
            )
            if isinstance(embeddings, torch.Tensor):
                embeddings = (
                    embeddings.detach().cpu().numpy()
                )
            elif isinstance(embeddings, np.ndarray):
                pass
            else:
                print(
                    "Unexpected embedding type:",
                    type(embeddings),
                    file=sys.stderr,
                    flush=True
                )
            embeddings = np.asarray(embeddings)
            print(
                "Embedding shape:",
                embeddings.shape,
                file=sys.stderr,
                flush=True
            )
            print(
                "Embedding dimensions:",
                embeddings.ndim,
                file=sys.stderr,
                flush=True
            )
            print(
                "Diarization labels:",
                labels,
                file=sys.stderr,
                flush=True
            )
            speaker_embeddings = {}
            if embeddings.ndim >= 2:
                for index, speaker in enumerate(labels):
                    if index < embeddings.shape[0]:
                        vector = embeddings[index]
                        if vector.ndim == 1 and np.all(np.isfinite(vector)):
                            speaker_embeddings[str(speaker)] = (
                                vector.tolist()
                            )

            # ------------------------------------------------
            # 4. Extract segments and restore session times.
            # ------------------------------------------------

            segments = []

            for segment, track, speaker in (
                diarization.itertracks(
                    yield_label=True
                )
            ):

                segments.append({

                    "start": float(
                        segment.start + window_start
                    ),

                    "end": float(
                        segment.end + window_start
                    ),

                    "speaker": speaker

                })

            # ------------------------------------------------
            # 5. Return structured result.
            # ------------------------------------------------

            result = {

                "speakers": labels,

                "segments": segments,

                "speaker_embeddings": speaker_embeddings,

                "window_start": window_start,

                "window_end": window_end

            }

            print(
                json.dumps(result),
                flush=True
            )

        except Exception as error:

            print(
                json.dumps({
                    "error": str(error)
                }),
                flush=True
            )


if __name__ == "__main__":
    main()

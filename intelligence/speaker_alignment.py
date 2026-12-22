def calculate_overlap(word_start, word_end, speaker_start, speaker_end):
    overlap_start = max(word_start, speaker_start)
    overlap_end = min(word_end, speaker_end)

    return max(0.0, overlap_end - overlap_start)


def assign_speaker(word, speaker_segments):
    word_duration = word["end"] - word["start"]

    if word_duration <= 0:
        return "UNKNOWN", 0.0

    scores = {}

    for speaker_segment in speaker_segments:
        overlap = calculate_overlap(
            word["start"],
            word["end"],
            speaker_segment["start"],
            speaker_segment["end"]
        )

        speaker = speaker_segment["speaker"]

        scores[speaker] = scores.get(speaker, 0.0) + overlap

    if not scores:
        return "UNKNOWN", 0.0

    best_speaker = max(scores, key=scores.get)
    confidence = scores[best_speaker] / word_duration

    # Require at least 50% temporal overlap
    if confidence < 0.50:
        return "UNKNOWN", confidence

    return best_speaker, min(confidence, 1.0)


def align_transcription_with_speakers(
    transcription_segments,
    speaker_segments
):
    aligned_transcript = []

    for segment in transcription_segments:
        aligned_words = []
        speaker_scores = {}

        for word in segment["words"]:
            speaker, confidence = assign_speaker(
                word,
                speaker_segments
            )

            word_result = {
                "start": word["start"],
                "end": word["end"],
                "text": word["text"],
                "speaker": speaker,
                "confidence": round(confidence, 2)
            }

            aligned_words.append(word_result)

            if speaker != "UNKNOWN":
                duration = max(0.0, word["end"] - word["start"])
                speaker_scores[speaker] = (
                    speaker_scores.get(speaker, 0.0) + duration * confidence
                )

        total_word_duration = sum(
            max(0.0, word["end"] - word["start"])
            for word in segment["words"]
        )

        if speaker_scores and total_word_duration > 0:
            sentence_speaker = max(speaker_scores, key=speaker_scores.get)
            sentence_confidence = (
                speaker_scores[sentence_speaker] / total_word_duration
            )

            if sentence_confidence < 0.60:
                sentence_speaker = "UNKNOWN"
        else:
            sentence_speaker = "UNKNOWN"
            sentence_confidence = 0.0

        aligned_transcript.append({
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"],
            "speaker": sentence_speaker,
            "confidence": round(sentence_confidence, 2),
            "words": aligned_words
        })

    return aligned_transcript

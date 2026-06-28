from faster_whisper import WhisperModel


class Transcriber:

    def __init__(
        self,
        model_name="large-v3",
        language="kn",
        device=None,
        compute_type=None,
        beam_size=5,
    ):

        if device is None:

            device = (
                "cuda"
                if __import__("torch").cuda.is_available()
                else "cpu"
            )

        if compute_type is None:

            if device == "cuda":

                compute_type = "int8_float16"

            else:

                compute_type = "int8"

        self.language = language

        self.beam_size = beam_size

        print()

        print(
            f"Loading Whisper {model_name}..."
        )

        self.model = WhisperModel(

            model_name,

            device=device,

            compute_type=compute_type,

            cpu_threads=4,

        )

        print(
            "Whisper loaded."
        )

    # ===================================================
    # Transcribe
    # ===================================================

    def transcribe(
        self,
        audio_path,
    ):

        segments, info = self.model.transcribe(

            audio_path,

            language=self.language,

            beam_size=self.beam_size,

            vad_filter=True,

            condition_on_previous_text=False,

            word_timestamps=False,

        )

        transcript = []

        segment_results = []

        for segment in segments:

            text = segment.text.strip()

            transcript.append(text)

            segment_results.append({

                "start": segment.start,

                "end": segment.end,

                "text": text,

            })

        return {

            "language": info.language,

            "language_probability":
                info.language_probability,

            "transcript":
                " ".join(transcript),

            "segments":
                segment_results,

        }

    # ===================================================
    # Pretty Print
    # ===================================================

    def print_result(
        self,
        result,
    ):

        print()

        print(
            f"Detected Language : "
            f"{result['language']}"
        )

        print(
            f"Confidence        : "
            f"{result['language_probability']:.3f}"
        )

        print()

        for seg in result["segments"]:

            print(

                f"[{seg['start']:.2f}s"

                f" -> "

                f"{seg['end']:.2f}s] "

                f"{seg['text']}"

            )
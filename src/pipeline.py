import json
from collections import defaultdict

from audio_extraction.audio_segment_extractor import AudioSegmentExtractor

from diarization.diarizer import Diarizer
from diarization.segment_iterator import SegmentIterator

from transcription.transcriber import Transcriber

from inference.embedding_extractor import EmbeddingExtractor

from inference.speech_classifier import (
    SpeechPredictor
)

from inference.gender_classifier import (
    GenderPredictor
)

from inference.ac_classifier import (
    ACPredictor
)

from utils.audio_preprocessor import AudioPreprocessor


class Pipeline:

    def __init__(

        self,

        manifest_path="manifest.json"

    ):

        self.manifest_path = manifest_path

        print()

        print("Loading pipeline...")

        self.transcriber = Transcriber()

        self.diarizer = Diarizer()

        self.embedding_extractor = (
            EmbeddingExtractor()
        )

        self.speech = SpeechPredictor()

        self.gender = GenderPredictor()

        self.ac = ACPredictor()

        self.preprocessor = AudioPreprocessor()

        print()

        print("Pipeline ready.")
    # =====================================================
    # RUN PIPELINE
    # =====================================================

    def run(

        self,

        audio_path

    ):  
        print()
        print("Preprocessing audio...")

        audio_path = self.preprocessor.preprocess(audio_path)

        print(f"Using: {audio_path}")

        # --------------------------------------------
        # Transcription
        # --------------------------------------------

        print()

        print("Running transcription...")

        transcription = self.transcriber.transcribe(
            audio_path
        )

        # --------------------------------------------
        # Diarization
        # --------------------------------------------

        print()

        print("Running diarization...")

        rttm_path = self.diarizer.diarize(
            audio_path
        )

        # --------------------------------------------
        # Helpers
        # --------------------------------------------

        iterator = SegmentIterator(
            rttm_path
        )

        audio = AudioSegmentExtractor(
            audio_path
        )

        # --------------------------------------------
        # Speaker Results
        # --------------------------------------------

        speaker_results = defaultdict(list)

        print()
        for segment in iterator.segments():
            print(segment)

        print("Running classifiers...")

        speakers = iterator.by_speaker()

        for speaker, segments in speakers.items():

            merged_audio = []

            for seg in segments:

                samples = audio.extract(
                    seg["start"],
                    seg["end"]
                )

                if len(samples) > 0:
                    merged_audio.append(samples)

            if len(merged_audio) == 0:
                continue

            import numpy as np

            samples = np.concatenate(merged_audio)

            print("=" * 80)
            print(speaker)
            print(f"Segments merged : {len(segments)}")
            print(f"Samples         : {len(samples)}")
            print(f"Duration        : {len(samples)/16000:.2f}s")

            embeddings = self.embedding_extractor.extract_array(samples)

            if len(embeddings) == 0:
                continue

            print("Embedding shape:", embeddings.shape)
            print(embeddings[0][:10])

            speech = self.speech.predict(
                embeddings
            )

            gender = self.gender.predict(
                embeddings
            )

            ac = self.ac.predict(
                embeddings
            )

            print(json.dumps(gender, indent=4))

            speaker_results[speaker].append({

                "start": segments[0]["start"],

                "end": segments[-1]["end"],

                "speech": speech,

                "gender": gender,

                "ac": ac

            })

        return self.aggregate(
            transcription,
            speaker_results
        )
    # =====================================================
    # AGGREGATE RESULTS
    # =====================================================

    def aggregate(

        self,

        transcription,

        speaker_results

    ):

        results = {

            "language":

                transcription["language"],

            "language_probability":

                transcription[
                    "language_probability"
                ],

            "transcript":

                transcription[
                    "transcript"
                ],

            "segments":
                transcription["segments"],

            "speakers": []

        }

        for speaker, segments in speaker_results.items():

            speech_votes = defaultdict(int)

            gender_votes = defaultdict(int)

            ac_votes = defaultdict(int)

            speech_prob = defaultdict(float)

            gender_prob = defaultdict(float)

            ac_prob = defaultdict(float)

            for segment in segments:

                # -----------------------------
                # Speech
                # -----------------------------

                speech = segment["speech"]

                speech_votes[
                    speech[
                        "overall_prediction"
                    ]
                ] += 1

                for label, prob in speech[
                    "average_probability"
                ].items():

                    speech_prob[label] += prob

                # -----------------------------
                # Gender
                # -----------------------------

                gender = segment["gender"]

                gender_votes[
                    gender[
                        "overall_prediction"
                    ]
                ] += 1

                for label, prob in gender[
                    "average_probability"
                ].items():

                    gender_prob[label] += prob

                # -----------------------------
                # AC
                # -----------------------------

                ac = segment["ac"]

                ac_votes[
                    ac[
                        "overall_prediction"
                    ]
                ] += 1

                for label, prob in ac[
                    "average_probability"
                ].items():

                    ac_prob[label] += prob

            total = len(segments)

            results["speakers"].append({

                "speaker":

                    speaker,

                "segments":

                    total,

                "speech": {

                    "prediction":

                        max(

                            speech_votes,

                            key=speech_votes.get

                        ),

                    "vote_percentage": {

                        label:

                        round(

                            count
                            / total
                            * 100,

                            2

                        )

                        for label, count in speech_votes.items()

                    },

                    "average_probability": {

                        label:

                        round(

                            prob
                            / total,

                            4

                        )

                        for label, prob in speech_prob.items()

                    }

                },

                "gender": {

                    "prediction":

                        max(

                            gender_votes,

                            key=gender_votes.get

                        ),

                    "vote_percentage": {

                        label:

                        round(

                            count
                            / total
                            * 100,

                            2

                        )

                        for label, count in gender_votes.items()

                    },

                    "average_probability": {

                        label:

                        round(

                            prob
                            / total,

                            4

                        )

                        for label, prob in gender_prob.items()

                    }

                },

                "ac": {

                    "prediction":

                        max(

                            ac_votes,

                            key=ac_votes.get

                        ),

                    "vote_percentage": {

                        label:

                        round(

                            count
                            / total
                            * 100,

                            2

                        )

                        for label, count in ac_votes.items()

                    },

                    "average_probability": {

                        label:

                        round(

                            prob
                            / total,

                            4

                        )

                        for label, prob in ac_prob.items()

                    }

                }

            })

        return results
# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(

        description="Complete Speech Analysis Pipeline"

    )

    parser.add_argument(

        "audio",

        help="Input audio file"

    )

    parser.add_argument(

        "--output",

        default="results.json",

        help="Output JSON"

    )

    args = parser.parse_args()

    pipeline = Pipeline()

    results = pipeline.run(
        args.audio
    )

    with open(

        args.output,

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            results,

            f,

            indent=4,

            ensure_ascii=False

        )

    print()

    print("=" * 60)

    print("PIPELINE COMPLETE")

    print("=" * 60)

    print()

    print(
        f"Detected Language : "
        f"{results['language']}"
    )

    print()

    print("Speakers")

    print("-" * 60)

    for speaker in results["speakers"]:

        print()

        print(
            speaker["speaker"]
        )

        print(
            f"Segments : {speaker['segments']}"
        )

        print(
            f"Gender   : {speaker['gender']['prediction']}"
        )

        print(
            f"Speech   : {speaker['speech']['prediction']}"
        )

        print(
            f"AC       : {speaker['ac']['prediction']}"
        )

    print()

    print(
        f"Results saved to "
        f"{args.output}"
    )
import os

from .embedding_extractor import EmbeddingExtractor

from .ac_classifier import SpeechPredictor
from .gender_classifier import GenderPredictor
from .ac_classifier import ACPredictor


class InferencePipeline:

    def __init__(self):

        print("Loading models...")

        self.extractor = EmbeddingExtractor()

        self.speech = SpeechPredictor()

        self.gender = GenderPredictor()

        self.ac = ACPredictor()

        print("All models loaded.")

    def predict_speaker(
        self,
        audio_path
    ):

        embeddings = self.extractor.extract(
            audio_path
        )

        speech_result = self.speech.predict(
            embeddings
        )

        gender_result = self.gender.predict(
            embeddings
        )

        ac_result = self.ac.predict(
            embeddings
        )

        return {

            "speaker_file": os.path.basename(
                audio_path
            ),

            "speech": speech_result,

            "gender": gender_result,

            "ac": ac_result

        }

    def predict_directory(
        self,
        speaker_directory
    ):

        results = []

        speaker_files = sorted(

            f

            for f in os.listdir(
                speaker_directory
            )

            if f.endswith(".wav")

        )

        for speaker in speaker_files:

            path = os.path.join(

                speaker_directory,

                speaker

            )

            print(
                f"Processing {speaker}..."
            )

            results.append(

                self.predict_speaker(
                    path
                )

            )

        return results


if __name__ == "__main__":

    pipeline = InferencePipeline()

    results = pipeline.predict_directory(
        "speaker_audio"
    )

    print()

    print("=" * 60)

    for speaker in results:

        print()

        print(
            speaker["speaker_file"]
        )

        print("-" * 60)

        print(
            "Gender :",
            speaker["gender"]["overall_prediction"]
        )

        print(
            "Speech :",
            speaker["speech"]["overall_prediction"]
        )

        print(
            "AC :",
            speaker["ac"]["overall_prediction"]
        )

        print()

        print(
            "Speech vote percentages:"
        )

        print(
            speaker["speech"]["vote_percentage"]
        )

        print()

        print(
            "Gender vote percentages:"
        )

        print(
            speaker["gender"]["vote_percentage"]
        )

        print()

        print(
            "AC vote percentages:"
        )

        print(
            speaker["ac"]["vote_percentage"]
        )
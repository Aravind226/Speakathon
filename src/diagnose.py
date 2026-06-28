import argparse
import inspect
import json

import librosa
import numpy as np

import inference.embedding_extractor as embedding_module

from inference.embedding_extractor import EmbeddingExtractor
from inference.gender_classifier import GenderPredictor
from inference.speech_classifier import SpeechPredictor
from inference.ac_classifier import ACPredictor


# ============================================================
# Arguments
# ============================================================

parser = argparse.ArgumentParser(
    description="Diagnose a classifier."
)

parser.add_argument(
    "model",
    choices=[
        "gender",
        "speech",
        "ac",
        "adult_child",
    ],
    help="Classifier to test.",
)

parser.add_argument(
    "audio",
    help="Audio file.",
)

args = parser.parse_args()

AUDIO = args.audio

# ============================================================
# Select predictor
# ============================================================

if args.model == "gender":

    predictor = GenderPredictor()

elif args.model == "speech":

    predictor = SpeechPredictor()

else:

    predictor = ACPredictor()

# ============================================================
# Labels
# ============================================================

LABELS = {

    "gender": (
        "male",
        "female",
    ),

    "speech": (
        "typical",
        "atypical",
    ),

    "ac": (
        "adult",
        "child",
    ),

    "adult_child": (
        "adult",
        "child",
    ),
}

NEGATIVE_LABEL, POSITIVE_LABEL = LABELS[args.model]

# ============================================================
# Module info
# ============================================================

print("=" * 80)
print("MODULE INFO")
print("=" * 80)

print("Module:", embedding_module.__file__)

print()

print("=" * 80)
print("extract_array SOURCE")
print("=" * 80)

print(
    inspect.getsource(
        EmbeddingExtractor.extract_array
    )
)

# ============================================================
# Load extractor
# ============================================================

print()

print("=" * 80)
print("LOADING")
print("=" * 80)

extractor = EmbeddingExtractor()

audio, sr = librosa.load(
    AUDIO,
    sr=extractor.sample_rate,
)

print("Sample rate :", sr)
print("Audio length:", len(audio))
print("Duration    :", len(audio) / sr)

print()

print("Chunk size :", extractor.chunk_size)
print("Stride     :", extractor.stride)

starts = list(
    range(
        0,
        len(audio),
        extractor.stride,
    )
)

print()
print("Chunk starts:", starts)

# ============================================================
# Embeddings
# ============================================================

print()

print("=" * 80)
print("EMBEDDINGS")
print("=" * 80)

embeddings = extractor.extract_array(audio)

print(
    "Embedding shape:",
    embeddings.shape,
)

for i, emb in enumerate(embeddings):

    print()

    print(f"Embedding {i}")

    print(emb[:10])

# ============================================================
# Predictions
# ============================================================

results = predictor.predict(
    embeddings
)

print()

print("=" * 80)
print("CHUNK PREDICTIONS")
print("=" * 80)

for i, chunk in enumerate(
    results["chunks"],
    1,
):

    print(
        f"Chunk {i:02d}"
    )

    print(
        json.dumps(
            chunk,
            indent=4,
        )
    )

print()

print("=" * 80)
print("OVERALL")
print("=" * 80)

print(
    json.dumps(
        {
            "prediction":
                results[
                    "overall_prediction"
                ],

            "vote_percentage":
                results[
                    "vote_percentage"
                ],

            "average_probability":
                results[
                    "average_probability"
                ],
        },
        indent=4,
    )
)
import os
import sys
import numpy as np
import pandas as pd
import librosa
import torch

from datasets import load_dataset

from transformers import (
    Wav2Vec2Processor,
    Wav2Vec2Model
)

# =====================================================
# USAGE
# =====================================================

if len(sys.argv) != 3:

    print(
        "Usage:\n"
        "python3 extract_embeddings.py "
        "metadata.csv output.csv"
    )

    sys.exit(1)

METADATA_FILE = sys.argv[1]
OUTPUT_FILE = sys.argv[2]

# =====================================================
# CONFIG
# =====================================================

SAMPLE_RATE = 16000

CHUNK_SECONDS = 5

CHUNK_SIZE = SAMPLE_RATE * CHUNK_SECONDS

VAANI_CACHE = "/media/aravind/T7/data/raw/vaani"

BALANCE_RATIO = 2.0

filename = os.path.basename(
    METADATA_FILE
).lower()

if "train" in filename:

    STRIDE_SECONDS = 2.5

else:

    STRIDE_SECONDS = 5.0

STRIDE = int(
    SAMPLE_RATE * STRIDE_SECONDS
)

print()

print(f"Metadata : {METADATA_FILE}")
print(f"Output   : {OUTPUT_FILE}")

print(f"Chunk    : {CHUNK_SECONDS}s")
print(f"Stride   : {STRIDE_SECONDS}s")

# =====================================================
# DEVICE
# =====================================================

DEVICE = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"

)

print(
    "Using:",
    DEVICE
)

# =====================================================
# LOAD MODEL
# =====================================================

processor = Wav2Vec2Processor.from_pretrained(
    "facebook/wav2vec2-base"
)

model = Wav2Vec2Model.from_pretrained(
    "facebook/wav2vec2-base"
).to(
    DEVICE
)

model.eval()

# =====================================================
# LOAD METADATA
# =====================================================

df = pd.read_csv(
    METADATA_FILE
)

print()

print(
    f"Metadata rows: {len(df)}"
)

print()

print(
    "Loading Vaani dataset..."
)

vaani = load_dataset(

    "ARTPARK-IISc/Vaani-Atypical-Speech-Corpus",

    cache_dir=VAANI_CACHE

)

print(
    "Loaded."
)

rows = []
# =====================================================
# EXTRACTION LOOP
# =====================================================

for idx, row in df.iterrows():

    try:

        # -----------------------------------------
        # Load audio
        # -----------------------------------------

        if row["source"] == "commonvoice":

            audio, sr = librosa.load(
                row["filepath"],
                sr=SAMPLE_RATE
            )

        else:

            sample = vaani["train"][
                int(row["row_id"])
            ]

            audio_decoder = sample["audio"]

            audio_samples = (
                audio_decoder
                .get_all_samples()
            )

            audio = (
                audio_samples
                .data
                .numpy()
                .astype(np.float32)
                .squeeze()
            )

            sr = audio_samples.sample_rate

            if sr != SAMPLE_RATE:

                audio = librosa.resample(
                    audio,
                    orig_sr=sr,
                    target_sr=SAMPLE_RATE
                )

        audio = librosa.util.normalize(audio)

        if len(audio) < SAMPLE_RATE:
            continue

        # -----------------------------------------
        # Sliding window
        # -----------------------------------------

        for start in range(

            0,

            len(audio),

            STRIDE

        ):

            chunk = audio[
                start:start + CHUNK_SIZE
            ]

            if len(chunk) < SAMPLE_RATE:
                continue

            if len(chunk) < CHUNK_SIZE:

                chunk = np.pad(

                    chunk,

                    (
                        0,
                        CHUNK_SIZE - len(chunk)
                    )

                )

            inputs = processor(

                chunk,

                sampling_rate=SAMPLE_RATE,

                return_tensors="pt",

                return_attention_mask=True

            )

            inputs = {

                k: v.to(DEVICE)

                for k, v in inputs.items()

            }

            with torch.no_grad():

                outputs = model(**inputs)


            embedding = (
                    outputs.last_hidden_state
                    .mean(dim=1)
                    .squeeze()
                    .cpu()
                    .numpy()
                )

            out = {

                "label": row["label"],

                "source": row["source"],

                "speaker_id": row["speaker_id"],

                "severity": row["severity"],

                "language": row["language"]

            }

            for i, value in enumerate(
                embedding
            ):

                out[
                    f"emb_{i}"
                ] = float(value)

            rows.append(out)

        # -----------------------------------------
        # Progress
        # -----------------------------------------

        if (idx + 1) % 25 == 0:

            print(

                f"{idx+1}/{len(df)} files "

                f"| {len(rows)} embeddings"

            )

        # -----------------------------------------
        # Checkpoint
        # -----------------------------------------

        if (idx + 1) % 100 == 0:

            pd.DataFrame(rows).to_csv(

                OUTPUT_FILE,

                index=False

            )

            print(
                "Checkpoint saved."
            )

    except Exception as e:

        print()

        print(
            f"Failed row {idx}"
        )

        print(row)

        print(e)
# =====================================================
# FINAL SAVE
# =====================================================

print()
print("Preparing final dataset...")

emb_df = pd.DataFrame(rows)

print(f"Embeddings generated: {len(emb_df)}")
# -----------------------------------------------------
# SAVE
# -----------------------------------------------------

os.makedirs(

    os.path.dirname(
        OUTPUT_FILE
    ),

    exist_ok=True

)

emb_df.to_csv(

    OUTPUT_FILE,

    index=False

)

print()

print(
    "=================================="
)

print(
    "Finished!"
)

print(
    f"Saved {len(emb_df)} embeddings"
)

print(
    f"Output : {OUTPUT_FILE}"
)

print(
    "=================================="
)
import numpy as np
import pandas as pd
import torch
import librosa

from datasets import load_dataset
from transformers import (
    Wav2Vec2Processor,
    Wav2Vec2Model,
)

# ==================================================
# CONFIG
# ==================================================

METADATA_FILE = "csv_files/metadata_atypical.csv"
OUTPUT_FILE = "embeddings/wav2vec2_atypical_embeddings.csv"

COMMON_VOICE_LIMIT = 1000

CHUNK_SECONDS = 10
CHUNK_SIZE = 16000 * CHUNK_SECONDS

# ==================================================
# DEVICE
# ==================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using:", DEVICE)

# ==================================================
# MODEL
# ==================================================

print("Loading Wav2Vec2...")

processor = Wav2Vec2Processor.from_pretrained(
    "facebook/wav2vec2-base"
)

model = Wav2Vec2Model.from_pretrained(
    "facebook/wav2vec2-base"
).to(DEVICE)

model.eval()

# ==================================================
# LOAD METADATA
# ==================================================

df = pd.read_csv(METADATA_FILE)

atypical_df = df[df["label"] == "atypical"]

typical_df = (
    df[df["label"] == "typical"]
    .sample(
        n=min(COMMON_VOICE_LIMIT, len(df[df["label"] == "typical"])),
        random_state=42,
    )
)

df = pd.concat(
    [atypical_df, typical_df],
    ignore_index=True,
)

print(f"Typical   : {len(typical_df)}")
print(f"Atypical  : {len(atypical_df)}")
print(f"Total     : {len(df)}")

# ==================================================
# LOAD VAANI
# ==================================================

print("Loading Vaani dataset...")

vaani = load_dataset(
    "ARTPARK-IISc/Vaani-Atypical-Speech-Corpus",
    cache_dir="/media/aravind/T7/data/raw/vaani",
)

# ==================================================
# EXTRACT
# ==================================================

rows = []

for idx, row in df.iterrows():

    try:

        # --------------------------------------
        # LOAD AUDIO
        # --------------------------------------

        if row["source"] == "commonvoice":

            audio, sr = librosa.load(
                row["filepath"],
                sr=16000,
            )

        else:

            sample = vaani["train"][int(row["row_id"])]

            audio_obj = sample["audio"].get_all_samples()

            audio = (
                audio_obj.data
                .numpy()
                .squeeze()
                .astype(np.float32)
            )

            sr = audio_obj.sample_rate

            if sr != 16000:

                audio = librosa.resample(
                    audio,
                    orig_sr=sr,
                    target_sr=16000,
                )

        # --------------------------------------
        # BASIC CHECKS
        # --------------------------------------

        if len(audio) < 16000:
            continue

        if np.isnan(audio).any():
            print(f"NaN audio at file {idx}")
            continue

        peak = np.max(np.abs(audio))

        if peak > 0:
            audio = audio / peak

        # --------------------------------------
        # CHUNKING
        # --------------------------------------

        for start in range(
            0,
            len(audio),
            CHUNK_SIZE,
        ):

            chunk = audio[start:start + CHUNK_SIZE]

            if len(chunk) < 16000:
                continue

            if len(chunk) < CHUNK_SIZE:

                chunk = np.pad(
                    chunk,
                    (0, CHUNK_SIZE - len(chunk)),
                )

            inputs = processor(
                chunk,
                sampling_rate=16000,
                return_tensors="pt",
                padding=True,
            )

            inputs = {
                k: v.to(DEVICE)
                for k, v in inputs.items()
            }

            # --------------------------------------
            # FORWARD (NO AUTOCAST!)
            # --------------------------------------

            with torch.no_grad():

                outputs = model(**inputs)

            hidden = outputs.last_hidden_state

            if "attention_mask" in inputs:

                mask = inputs["attention_mask"].unsqueeze(-1)

                embedding = (
                    (hidden * mask).sum(dim=1)
                    / mask.sum(dim=1)
                )

            else:

                embedding = hidden.mean(dim=1)

            embedding = (
                embedding.squeeze()
                .cpu()
                .numpy()
            )

            if np.isnan(embedding).any():

                print(
                    f"NaN embedding at file {idx}"
                )

                continue

            out = {
                "label": row["label"],
                "source": row["source"],
                "severity": row["severity"],
            }

            for i, val in enumerate(embedding):
                out[f"emb_{i}"] = float(val)

            rows.append(out)

        # --------------------------------------
        # PROGRESS
        # --------------------------------------

        if (idx + 1) % 25 == 0:

            print(
                f"{idx+1}/{len(df)} files "
                f"| {len(rows)} embeddings"
            )

        # --------------------------------------
        # CHECKPOINT
        # --------------------------------------

        if (idx + 1) % 100 == 0:

            pd.DataFrame(rows).to_csv(
                OUTPUT_FILE,
                index=False,
            )

            print(
                f"Checkpoint saved "
                f"({len(rows)} embeddings)"
            )

    except Exception as e:

        print(
            f"Failed file {idx}: {e}"
        )

# ==================================================
# SAVE
# ==================================================

pd.DataFrame(rows).to_csv(
    OUTPUT_FILE,
    index=False,
)

print("\nDone.")
print(f"Generated {len(rows)} embeddings.")
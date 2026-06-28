import os
import numpy as np
import torch
import librosa
import pandas as pd

from transformers import (
    Wav2Vec2Processor,
    Wav2Vec2Model
)

CSV_FILE = "csv_files/sep28k_dataset.csv"
OUTPUT_FILE = "embeddings/sep28k_chunk_embeddings.csv"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using:", DEVICE)

processor = Wav2Vec2Processor.from_pretrained(
    "facebook/wav2vec2-base"
)

model = Wav2Vec2Model.from_pretrained(
    "facebook/wav2vec2-base"
).to(DEVICE)

model.eval()

df = pd.read_csv(CSV_FILE)

rows = []

chunk_size = 16000 * 5

for idx, row in df.iterrows():

    path = row["clip_path"]
    label = row["label"]

    try:

        audio, sr = librosa.load(
            path,
            sr=16000
        )

        if len(audio) == 0:
            continue

        chunks_created = 0

        for start in range(
            0,
            len(audio),
            chunk_size
        ):

            chunk = audio[
                start:start + chunk_size
            ]

            if len(chunk) < 16000:
                continue

            if len(chunk) < chunk_size:

                chunk = np.pad(
                    chunk,
                    (
                        0,
                        chunk_size - len(chunk)
                    )
                )

            inputs = processor(
                chunk,
                sampling_rate=16000,
                return_tensors="pt"
            )

            inputs = {
                k: v.to(DEVICE)
                for k, v in inputs.items()
            }

            with torch.no_grad():

                outputs = model(
                    **inputs
                )

                embedding = (
                    outputs.last_hidden_state
                    .mean(dim=1)
                    .squeeze()
                    .cpu()
                    .numpy()
                )

            output_row = {
                "label": label
            }

            for i, value in enumerate(
                embedding
            ):
                output_row[
                    f"emb_{i}"
                ] = float(value)

            rows.append(
                output_row
            )

            chunks_created += 1

        if (idx + 1) % 100 == 0:

            print(
                f"Processed {idx+1}/{len(df)} "
                f"Files | Embeddings: {len(rows)}"
            )

        if (idx + 1) % 500 == 0:

            pd.DataFrame(rows).to_csv(
                OUTPUT_FILE,
                index=False
            )

    except Exception as e:

        print(
            f"Failed {path}: {e}"
        )

pd.DataFrame(rows).to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    f"\nGenerated {len(rows)} embeddings"
)
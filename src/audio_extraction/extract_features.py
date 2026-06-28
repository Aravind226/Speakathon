import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import os

DATA_DIR = "data/clean"

rows = []

for file in os.listdir(DATA_DIR):

    if not file.lower().endswith(".wav"):
        continue

    path = os.path.join(DATA_DIR, file)

    try:
        y, sr = sf.read(path)

        # convert stereo -> mono
        if len(y.shape) > 1:
            y = y.mean(axis=1)

        # resample to 16kHz
        if sr != 16000:
            y = librosa.resample(
                y,
                orig_sr=sr,
                target_sr=16000
            )
            sr = 16000

        mfcc = librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=13
        )

        mfcc_means = np.mean(mfcc, axis=1)

        zcr = np.mean(
            librosa.feature.zero_crossing_rate(y)
        )

        rms = np.mean(
            librosa.feature.rms(y=y)
        )

        row = {
            "filename": file,
            "zcr": zcr,
            "rms": rms
        }

        for i, val in enumerate(mfcc_means):
            row[f"mfcc_{i+1}"] = val

        rows.append(row)

        print(f"Processed {file}")

    except Exception as e:
        print(f"Failed {file}: {e}")

df = pd.DataFrame(rows)

os.makedirs("data/features", exist_ok=True)

df.to_csv(
    "data/features/features.csv",
    index=False
)

print(df.head())
print(f"\nProcessed {len(df)} files")
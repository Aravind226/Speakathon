import os
import random
import pandas as pd
from sklearn.model_selection import train_test_split

# =====================================================
# CONFIG
# =====================================================

INPUT_FILE = "csv_files/metadata_atypical.csv"

OUTPUT_DIR = "csv_files"

SEED = 42

random.seed(SEED)

# =====================================================
# LOAD
# =====================================================

df = pd.read_csv(INPUT_FILE)

print(df.head())
print()

print("Total rows:", len(df))

# =====================================================
# SPLIT DATASETS
# =====================================================

common_df = df[
    df["source"] == "commonvoice"
].copy()

vaani_df = df[
    df["source"] == "vaani"
].copy()

print()

print("Common Voice:", len(common_df))
print("Vaani       :", len(vaani_df))

# =====================================================
# COMMON VOICE
# =====================================================

cv_train, cv_temp = train_test_split(
    common_df,
    test_size=0.30,
    random_state=SEED,
    shuffle=True,
    stratify=common_df["label"]
)

cv_val, cv_test = train_test_split(
    cv_temp,
    test_size=0.50,
    random_state=SEED,
    shuffle=True,
    stratify=cv_temp["label"]
)

# =====================================================
# VAANI
# =====================================================

speakers = list(
    vaani_df["speaker_id"].unique()
)

random.shuffle(speakers)

n = len(speakers)

train_end = int(0.70 * n)
val_end = int(0.85 * n)

train_speakers = set(
    speakers[:train_end]
)

val_speakers = set(
    speakers[train_end:val_end]
)

test_speakers = set(
    speakers[val_end:]
)

vaani_train = vaani_df[
    vaani_df["speaker_id"].isin(train_speakers)
]

vaani_val = vaani_df[
    vaani_df["speaker_id"].isin(val_speakers)
]

vaani_test = vaani_df[
    vaani_df["speaker_id"].isin(test_speakers)
]

# =====================================================
# VERIFY
# =====================================================

assert len(
    train_speakers & val_speakers
) == 0

assert len(
    train_speakers & test_speakers
) == 0

assert len(
    val_speakers & test_speakers
) == 0

print()

print("Unique speakers")
print("----------------")
print("Train:", len(train_speakers))
print("Val  :", len(val_speakers))
print("Test :", len(test_speakers))

# =====================================================
# MERGE
# =====================================================

train = pd.concat(
    [
        cv_train,
        vaani_train
    ],
    ignore_index=True
)

val = pd.concat(
    [
        cv_val,
        vaani_val
    ],
    ignore_index=True
)

test = pd.concat(
    [
        cv_test,
        vaani_test
    ],
    ignore_index=True
)

train = train.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

val = val.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

test = test.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

# =====================================================
# SAVE
# =====================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

train.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "train_metadata.csv"
    ),
    index=False
)

val.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "val_metadata.csv"
    ),
    index=False
)

test.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "test_metadata.csv"
    ),
    index=False
)

# =====================================================
# SUMMARY
# =====================================================

print()
print("Saved metadata splits.")
print()

for name, split in [
    ("Train", train),
    ("Validation", val),
    ("Test", test)
]:

    print(f"{name}")

    print(
        split["label"]
        .value_counts()
    )

    print()

    print(
        split["source"]
        .value_counts()
    )

    print()

print("Done.")
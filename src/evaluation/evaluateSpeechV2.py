import torch
import pandas as pd

from collections import Counter
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

from model import SpeechClassifier


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using:", DEVICE)

# ----------------------------
# Load Embeddings
# ----------------------------

df = pd.read_csv(
    "embeddings/sep28k_chunk_embeddings.csv"
)

X = df.drop(
    columns=["label"]
).values

y = df["label"].values

X = torch.tensor(
    X,
    dtype=torch.float32
).to(DEVICE)

# ----------------------------
# Load Model
# ----------------------------

model = SpeechClassifier().to(
    DEVICE
)

model.load_state_dict(
    torch.load(
        "models/speech_classifier_v2.pth",
        map_location=DEVICE
    )
)

model.eval()

# ----------------------------
# Predict
# ----------------------------

with torch.no_grad():

    outputs = model(X)

    probs = torch.softmax(
        outputs,
        dim=1
    )

    preds = torch.argmax(
        probs,
        dim=1
    ).cpu().numpy()

# ----------------------------
# Stats
# ----------------------------

print("\nPrediction Counts")
print(
    Counter(preds)
)

print("\nGround Truth Counts")
print(
    Counter(y)
)

cm = confusion_matrix(
    y,
    preds
)

print("\nConfusion Matrix")
print(cm)

print("\nClassification Report")

print(
    classification_report(
        y,
        preds,
        target_names=[
            "Typical",
            "Atypical"
        ]
    )
)
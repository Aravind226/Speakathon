import torch
import pandas as pd

from collections import Counter
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

from model import AdultChildClassifier

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using:", DEVICE)

# ----------------------------
# Load Test Data
# ----------------------------

df = pd.read_csv(
    "embeddings/adult_child_test_embeddings.csv"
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

model = AdultChildClassifier().to(
    DEVICE
)

model.load_state_dict(
    torch.load(
        "models/adult_child_classifier.pth",
        map_location=DEVICE
    )
)

model.eval()

# ----------------------------
# Predict
# ----------------------------

with torch.no_grad():

    outputs = model(X)

    preds = torch.argmax(
        outputs,
        dim=1
    ).cpu().numpy()

# ----------------------------
# Metrics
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
            "Adult",
            "Child"
        ]
    )
)
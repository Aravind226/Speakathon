import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from sklearn.utils.class_weight import compute_class_weight

from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler
)

# =====================================================
# CONFIG
# =====================================================

TRAIN_FILE = "embeddings/train_embeddings.csv"
VAL_FILE = "embeddings/val_embeddings.csv"
TEST_FILE = "embeddings/test_embeddings.csv"

MODEL_PATH = "models/atypical_classifier.pth"
SCALER_PATH = "models/scaler.pkl"

BATCH_SIZE = 128

EPOCHS = 50

LEARNING_RATE = 1e-3

PATIENCE = 5

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Using:", DEVICE)

# =====================================================
# LOAD DATA
# =====================================================

train_df = pd.read_csv(TRAIN_FILE)
val_df = pd.read_csv(VAL_FILE)
test_df = pd.read_csv(TEST_FILE)

print()

print("Train:", train_df.shape)
print("Val  :", val_df.shape)
print("Test :", test_df.shape)

# =====================================================
# LABELS
# =====================================================

label_map = {
    "typical": 0,
    "atypical": 1
}

for df in (
    train_df,
    val_df,
    test_df
):
    df["label"] = df["label"].map(label_map)

feature_cols = [
    c
    for c in train_df.columns
    if c.startswith("emb_")
]

print()

print(
    "Embedding dimension:",
    len(feature_cols)
)

# =====================================================
# STANDARD SCALER
# =====================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(
    train_df[feature_cols]
)

X_val = scaler.transform(
    val_df[feature_cols]
)

X_test = scaler.transform(
    test_df[feature_cols]
)

os.makedirs(
    "models",
    exist_ok=True
)

joblib.dump(
    scaler,
    SCALER_PATH
)

print()

print("Scaler saved.")

# =====================================================
# LABELS
# =====================================================

y_train = train_df["label"].values
y_val = val_df["label"].values
y_test = test_df["label"].values

# =====================================================
# DATASET
# =====================================================

class EmbeddingDataset(Dataset):

    def __init__(
        self,
        X,
        y
    ):

        self.X = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            y,
            dtype=torch.long
        )

    def __len__(self):

        return len(
            self.y
        )

    def __getitem__(
        self,
        idx
    ):

        return (
            self.X[idx],
            self.y[idx]
        )

train_ds = EmbeddingDataset(
    X_train,
    y_train
)

val_ds = EmbeddingDataset(
    X_val,
    y_val
)

test_ds = EmbeddingDataset(
    X_test,
    y_test
)

# =====================================================
# WEIGHTED SAMPLER
# =====================================================

class_counts = np.bincount(
    y_train
)

weights = 1.0 / class_counts

sample_weights = np.array([
    weights[label]
    for label in y_train
])

sampler = WeightedRandomSampler(
    sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

# =====================================================
# DATALOADERS
# =====================================================

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    sampler=sampler
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# =====================================================
# CLASS WEIGHTS
# =====================================================

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1]),
    y=y_train
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(DEVICE)

print()

print(
    "Class weights:",
    class_weights
)
# =====================================================
# MODEL
# =====================================================

class SpeechClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(768, 256),

            nn.BatchNorm1d(256),

            nn.ReLU(),

            nn.Dropout(0.30),

            nn.Linear(256, 128),

            nn.BatchNorm1d(128),

            nn.ReLU(),

            nn.Dropout(0.25),

            nn.Linear(128, 64),

            nn.ReLU(),

            nn.Dropout(0.20),

            nn.Linear(64, 2)

        )

    def forward(self, x):

        return self.net(x)


model = SpeechClassifier().to(
    DEVICE
)

print()

print(model)

# =====================================================
# LOSS
# =====================================================

criterion = nn.CrossEntropyLoss()

# =====================================================
# OPTIMIZER
# =====================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=1e-4

)

# =====================================================
# LR SCHEDULER
# =====================================================

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode="max",

    factor=0.5,

    patience=2,

    min_lr=1e-6

)

# =====================================================
# TRAINING STATE
# =====================================================

best_f1 = 0.0

epochs_without_improvement = 0

print()

print("Ready to train.")

print(
    f"Learning Rate : {LEARNING_RATE}"
)

print(
    f"Epochs        : {EPOCHS}"
)

print(
    f"Batch Size    : {BATCH_SIZE}"
)

print(
    f"Patience      : {PATIENCE}"
)
# =====================================================
# TRAINING
# =====================================================

for epoch in range(EPOCHS):

    # -----------------------------
    # Train
    # -----------------------------

    model.train()

    train_loss = 0.0

    for X, y in train_loader:

        X = X.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()

        logits = model(X)

        loss = criterion(
            logits,
            y
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # -----------------------------
    # Validation
    # -----------------------------

    model.eval()

    val_loss = 0.0

    preds = []
    labels = []

    with torch.no_grad():

        for X, y in val_loader:

            X = X.to(DEVICE)
            y = y.to(DEVICE)

            logits = model(X)

            loss = criterion(
                logits,
                y
            )

            val_loss += loss.item()

            pred = torch.argmax(
                logits,
                dim=1
            )

            preds.extend(
                pred.cpu().numpy()
            )

            labels.extend(
                y.cpu().numpy()
            )

    val_loss /= len(val_loader)

    val_acc = accuracy_score(
        labels,
        preds
    )

    val_f1 = f1_score(
        labels,
        preds
    )

    scheduler.step(
        val_f1
    )

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch {epoch+1:02d}"
        f" | Train Loss {train_loss:.4f}"
        f" | Val Loss {val_loss:.4f}"
        f" | Val Acc {val_acc:.4f}"
        f" | Val F1 {val_f1:.4f}"
        f" | LR {current_lr:.6f}"
    )

    # -----------------------------
    # Save best model
    # -----------------------------

    if val_f1 > best_f1:

        best_f1 = val_f1

        epochs_without_improvement = 0

        torch.save(
    {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_f1": best_f1,
        "epoch": epoch
    },
    MODEL_PATH
)

        print(
            "✓ Best model saved."
        )

    else:

        epochs_without_improvement += 1

    # -----------------------------
    # Early stopping
    # -----------------------------

    if epochs_without_improvement >= PATIENCE:

        print()

        print(
            "Early stopping."
        )

        break

# =====================================================
# LOAD BEST MODEL
# =====================================================

print()

print("Loading best model...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model"]
)

print(
    f"Best validation F1: {checkpoint['best_f1']:.4f}"
)

print(
    f"Saved after epoch: {checkpoint['epoch'] + 1}"
)
# =====================================================
# TEST EVALUATION
# =====================================================

preds = []
labels = []

with torch.no_grad():

    for X, y in test_loader:

        X = X.to(DEVICE)

        logits = model(X)

        pred = torch.argmax(
            logits,
            dim=1
        )

        preds.extend(
            pred.cpu().numpy()
        )

        labels.extend(
            y.numpy()
        )

# =====================================================
# RESULTS
# =====================================================

print()

print(
    "=" * 60
)

print(
    "TEST RESULTS"
)

print(
    "=" * 60
)

acc = accuracy_score(
    labels,
    preds
)

f1 = f1_score(
    labels,
    preds
)

print()

print(
    f"Accuracy : {acc:.4f}"
)

print(
    f"F1 Score : {f1:.4f}"
)

print()

print(
    "Confusion Matrix"
)

print(
    confusion_matrix(
        labels,
        preds
    )
)

print()

print(
    classification_report(
        labels,
        preds,
        target_names=[
            "Typical",
            "Atypical"
        ]
    )
)

print()

print(
    f"Best Validation F1 : {best_f1:.4f}"
)

print()

print(
    f"Model saved to {MODEL_PATH}"
)

print(
    f"Scaler saved to {SCALER_PATH}"
)
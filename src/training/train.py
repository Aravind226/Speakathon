import torch
import pandas as pd

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from dataset import EmbeddingDataset
from model import SpeechClassifier


device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using:", device)

df = pd.read_csv(
    "gender_embeddings.csv"
)

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["label"],
    random_state=42
)

train_ds = EmbeddingDataset(
    train_df
)

test_ds = EmbeddingDataset(
    test_df
)

train_loader = DataLoader(
    train_ds,
    batch_size=128,
    shuffle=True
)

test_loader = DataLoader(
    test_ds,
    batch_size=128
)

model = SpeechClassifier().to(device)

criterion = torch.nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)
epochs = 20

for epoch in range(epochs):

    model.train()

    running_loss = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        outputs = model(X_batch)

        loss = criterion(
            outputs,
            y_batch
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)

    print(
        f"Epoch {epoch+1}/{epochs} "
        f"Loss: {avg_loss:.4f}"
    )

from sklearn.metrics import accuracy_score

model.eval()

predictions = []
targets = []

with torch.no_grad():

    for X_batch, y_batch in test_loader:

        X_batch = X_batch.to(device)

        outputs = model(X_batch)

        preds = outputs.argmax(dim=1)

        predictions.extend(
            preds.cpu().numpy()
        )

        targets.extend(
            y_batch.numpy()
        )


torch.save(model.state_dict(), "models/gender_classifier.pth")
print("Model saved.")
acc = accuracy_score(
    targets,
    predictions
)

print(
    f"Accuracy: {acc:.4f}"
)

from sklearn.metrics import classification_report

print(
    classification_report(
        targets,
        predictions
    )
)
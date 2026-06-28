import torch
import pandas as pd

from torch import nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report
)


TRAIN_CSV = "embeddings/adult_child_train_embeddings.csv"
TEST_CSV = "embeddings/adult_child_test_embeddings.csv"


class SpeechDataset(Dataset):

    def __init__(self, dataframe):

        self.X = torch.tensor(
            dataframe.drop(
                columns=["label"]
            ).values,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            dataframe["label"].values,
            dtype=torch.long
        )

    def __len__(self):

        return len(self.y)

    def __getitem__(self, idx):

        return (
            self.X[idx],
            self.y[idx]
        )


class SpeechClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 2)
        )

    def forward(self, x):

        return self.network(x)


device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Using:", device)


train_df = pd.read_csv(TRAIN_CSV)
test_df = pd.read_csv(TEST_CSV)

print("Train Shape:", train_df.shape)
print("Test Shape:", test_df.shape)


train_dataset = SpeechDataset(
    train_df
)

test_dataset = SpeechDataset(
    test_df
)

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False
)


model = SpeechClassifier().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


EPOCHS = 20

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        outputs = model(
            X_batch
        )

        loss = criterion(
            outputs,
            y_batch
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch+1}/{EPOCHS} "
        f"Loss: {total_loss:.4f}"
    )


torch.save(
    model.state_dict(),
    "models/adult_child_classifier.pth"
)

print("Model saved.")


model.eval()

y_true = []
y_pred = []

with torch.no_grad():

    for X_batch, y_batch in test_loader:

        X_batch = X_batch.to(device)

        outputs = model(
            X_batch
        )

        preds = torch.argmax(
            outputs,
            dim=1
        )

        y_true.extend(
            y_batch.numpy()
        )

        y_pred.extend(
            preds.cpu().numpy()
        )


print(
    "Accuracy:",
    accuracy_score(
        y_true,
        y_pred
    )
)

print(
    classification_report(
        y_true,
        y_pred
    )
)
import joblib
import numpy as np
import torch
import torch.nn as nn


# =====================================================
# MODEL ARCHITECTURES
# =====================================================

class SmallMLP(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(64, num_classes)

        )

    def forward(self, x):

        return self.net(x)


class LargeMLP(nn.Module):

    def __init__(self, num_classes):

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

            nn.Linear(64, num_classes)

        )

    def forward(self, x):

        return self.net(x)


# =====================================================
# BASE PREDICTOR
# =====================================================

class BasePredictor:

    def __init__(

        self,

        model_path,

        scaler_path,

        labels,

        threshold=0.5,

    ):

        self.device = torch.device(

            "cuda"

            if torch.cuda.is_available()

            else "cpu"

        )

        self.labels = labels

        self.threshold = threshold

        # -----------------------------------------
        # Scaler
        # -----------------------------------------

        if scaler_path is not None:

            self.scaler = joblib.load(
                scaler_path
            )

        else:

            self.scaler = None

        # -----------------------------------------
        # Load checkpoint
        # -----------------------------------------

        checkpoint = torch.load(

            model_path,

            map_location=self.device

        )

        state = (

            checkpoint["model"]

            if isinstance(checkpoint, dict)

            and "model" in checkpoint

            else checkpoint

        )

        # -----------------------------------------
        # Rename network -> net
        # -----------------------------------------

        if any(

            k.startswith("network.")

            for k in state.keys()

        ):

            state = {

                k.replace(
                    "network.",
                    "net."
                ): v

                for k, v in state.items()

            }

        # -----------------------------------------
        # Detect architecture
        # -----------------------------------------

        if "net.11.weight" in state:

            print("Loading LargeMLP")

            self.model = LargeMLP(
                len(labels)
            )

        else:

            print("Loading SmallMLP")

            self.model = SmallMLP(
                len(labels)
            )

        self.model = self.model.to(
            self.device
        )

        self.model.load_state_dict(
            state
        )

        self.model.eval()

    # =====================================================
    # PREDICT
    # =====================================================

    def predict(

        self,

        embeddings,

    ):

        if len(embeddings) == 0:

            raise RuntimeError(
                "No embeddings received."
            )

        if self.scaler is not None:

            embeddings = self.scaler.transform(
                embeddings
            )

        X = torch.tensor(

            embeddings,

            dtype=torch.float32,

            device=self.device

        )

        with torch.no_grad():

            logits = self.model(X)

            probs = torch.softmax(

                logits,

                dim=1

            ).cpu().numpy()

        votes = np.zeros(
            len(self.labels),
            dtype=np.int32
        )

        avg_probs = np.zeros(
            len(self.labels),
            dtype=np.float32
        )

        chunk_results = []

        for p in probs:

            pred = int(np.argmax(p))

            votes[pred] += 1

            avg_probs += p

            chunk_results.append({

                "prediction":
                    self.labels[pred],

                "probabilities": {

                    self.labels[i]: float(p[i])

                    for i in range(
                        len(self.labels)
                    )

                }

            })

        avg_probs /= len(probs)

        return {

            "overall_prediction":

                self.labels[
                    int(np.argmax(votes))
                ],

            "vote_percentage": {

                self.labels[i]:

                float(
                    votes[i]
                    /
                    len(probs)
                    * 100
                )

                for i in range(
                    len(self.labels)
                )

            },

            "average_probability": {

                self.labels[i]:

                float(avg_probs[i])

                for i in range(
                    len(self.labels)
                )

            },

            "chunks":
                chunk_results

        }